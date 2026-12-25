---
title: Reading an exported program
dek: An ExportedProgram is a list of operations, a table that says where each input comes from, and a list of promises about sizes. Reading it is the most useful skill in this guide.
sum:
  - "The **graph** is a flat list of nodes. There are six kinds; in practice you see placeholders, function calls and one output."
  - "Weights are not inside the graph. They are inputs, and the **graph signature** says which input is which weight."
  - "Each node carries its shape, its type and the line of Python it came from, in `node.meta`."
  - "`program.module()` turns it back into something you can call. `torch.export.save` writes a `.pt2` file, which is a ZIP archive with JSON and raw weights."
near:
  - { u: "quantization/05_graph_representation", t: "Quantization: Q/DQ in the graph", w: "What a quantizer adds to this list." }
  - { u: "pytorch-essentials/appendix_a_internals", t: "PyTorch: Inside PyTorch", w: "ATen and the dispatcher, from which these names come." }
  - { u: "security/", t: "Security", w: "Why it matters that a model file is data and not code." }
quiz:
  - { q: "Why are the weights inputs of the graph?", a: "So that the graph describes only the calculation. The weights can be stored, replaced, quantized or shared without touching it." }
  - { q: "What does `BUFFER_MUTATION` in the output part of a signature mean?", a: "The model changes one of its buffers, for example a running mean or a KV cache. The graph itself is pure, so the new value is returned as an extra output, and the signature says where it has to be written." }
  - { q: "How do you find the Python line that produced a strange node?", a: "Look at `node.meta['stack_trace']`, or print the program. It shows the file and line above each operation." }
ten: |
  When you buy a shelf that you put together yourself, there is a leaflet in the box. It has a list of parts: A is the long board, B the short one. Then come the steps: put A into B. The boards are not in the leaflet, only their letters.

  An exported model looks just the same. There is a list of parts, and there are steps. If the shelf wobbles, you go through the steps one by one until you find the one that is wrong.
try: "Build something out of ten bricks. Write a parts list with letters and steps that use only the letters. Can someone build it who has never seen it?"
src: [pt-export, pt-export-ir, pt2-archive, fx-paper, pt-216]
---

```python
import torch, net

program = torch.export.export(net.load(), (torch.randn(2, 1, 8, 8),))
print(program.graph_module.code.strip()[:1180])
```
```text
def forward(self, p_conv_weight, p_bn_weight, p_bn_bias, p_fc_weight, p_fc_bias, b_bn_running_mean, b_bn_running_var, b_bn_num_batches_tracked, x):
    conv2d = torch.ops.aten.conv2d.default(x, p_conv_weight, None, [1, 1], [1, 1]);  x = p_conv_weight = None
    batch_norm = torch.ops.aten.batch_norm.default(conv2d, p_bn_weight, p_bn_bias, b_bn_running_mean, b_bn_running_var, False, 0.1, 1e-05, False);  conv2d = p_bn_weight = p_bn_bias = b_bn_running_mean = b_bn_running_var = None
    relu = torch.ops.aten.relu.default(batch_norm);  batch_norm = None
    adaptive_avg_pool2d = torch.ops.aten.adaptive_avg_pool2d.default(relu, [4, 4]);  relu = None
    flatten = torch.ops.aten.flatten.using_ints(adaptive_avg_pool2d, 1);  adaptive_avg_pool2d = None
    linear = torch.ops.aten.linear.default(flatten, p_fc_weight, p_fc_bias);  flatten = p_fc_weight = p_fc_bias = None
    return (linear,)
```

It is printed as Python for your convenience, but it is a data structure: a list of **nodes**, each with a target, arguments and a value it produces.

<figure class="plate" data-fig="node"><figcaption><b>One node, taken apart.</b> The name of an operator has a namespace, a base name and an overload, because the same operation can exist with different kinds of arguments.</figcaption></figure>

## Who is who

The graph takes nine inputs, although you call the model with one. The **signature** explains it.

```python
import torch, net

program = torch.export.export(net.load(), (torch.randn(2, 1, 8, 8),))
for s in program.graph_signature.input_specs:
    print(f"{s.arg.name:26} {s.kind.name:11} {s.target or ''}")
print("state dict:", sum(v.numel() for v in program.state_dict.values()), "numbers, kept outside the graph")
```
```text
p_conv_weight              PARAMETER   conv.weight
p_bn_weight                PARAMETER   bn.weight
p_bn_bias                  PARAMETER   bn.bias
p_fc_weight                PARAMETER   fc.weight
p_fc_bias                  PARAMETER   fc.bias
b_bn_running_mean          BUFFER      bn.running_mean
b_bn_running_var           BUFFER      bn.running_var
b_bn_num_batches_tracked   BUFFER      bn.num_batches_tracked
x                          USER_INPUT
state dict: 2779 numbers, kept outside the graph
```

This separation is called **lifting**. The graph becomes a pure function: everything it needs comes in at the top, everything it produces goes out at the bottom. A model that writes into itself must be rewritten to fit this rule, and export does it for you:

```python
import torch

class Counter(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.register_buffer("seen", torch.zeros(1))
    def forward(self, x):
        self.seen += x.shape[0]                 # writes into the model
        return x * 2

program = torch.export.export(Counter(), (torch.ones(3, 2),)).run_decompositions({})
print(program.graph_module.code.strip())
for s in program.graph_signature.output_specs:
    print(s.kind.name, "->", s.target)
```
```text
def forward(self, b_seen, x):
    add = torch.ops.aten.add.Tensor(b_seen, 3);  b_seen = None
    mul = torch.ops.aten.mul.Tensor(x, 2);  x = None
    return (add, mul)
BUFFER_MUTATION -> seen
USER_OUTPUT -> None
```

The `add_` in place has become an ordinary `add`, and its result is returned in addition. **Functionalization** is the name of this rewrite. Without side effects a compiler may reorder, merge and delete operations without asking who else is watching.

<div class="lab" data-lab="reader"></div>

## Into a file and back

```python
import io, zipfile, torch, net

program = torch.export.export(net.load(), (torch.randn(2, 1, 8, 8),))
torch.export.save(program, "digits.pt2")
with zipfile.ZipFile("digits.pt2") as z:
    for i in z.infolist():
        if "weight_" in i.filename or "models/" in i.filename: print(f"{i.file_size:7} bytes  {i.filename}")

again = torch.export.load("digits.pt2")
x, y, xt, yt = net.digits()
print("same answers:", torch.equal(again.module()(xt[:2]), program.module()(xt[:2])))
```
```text
    576 bytes  digits/data/weights/weight_0
     64 bytes  digits/data/weights/weight_1
     64 bytes  digits/data/weights/weight_2
  10240 bytes  digits/data/weights/weight_3
     40 bytes  digits/data/weights/weight_4
     64 bytes  digits/data/weights/weight_5
     64 bytes  digits/data/weights/weight_6
      8 bytes  digits/data/weights/weight_7
  10859 bytes  digits/models/model.json
same answers: True
```

The archive contains JSON for the graph and raw bytes for the weights, nothing that would be executed on loading. A file from `torch.save(model)` is different: it is a pickle, and opening one from a stranger can run a stranger's code. [Security](https://divine-benevolence.github.io/security/) has a chapter on that.

<div class="note" markdown="1">
**A program is not a module.** You cannot call `program(x)`. `program.module()` gives you something callable for testing, with checks that your input has the promised shape.
</div>

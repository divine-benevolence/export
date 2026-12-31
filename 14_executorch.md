---
title: ExecuTorch
dek: ExecuTorch runs exported PyTorch programs without PyTorch. All decisions are made ahead of time, so that what remains on the device is a small C++ loop over a list of kernels.
sum:
  - "The route is `torch.export`, then `to_edge_transform_and_lower` with a **partitioner**, then `to_executorch`. The result is a `.pte` file."
  - "A **delegate** takes over parts of the graph for a certain chip or library: XNNPACK, Core ML, Qualcomm, Arm Ethos-U, Vulkan and others. What nobody claims runs on portable kernels."
  - "The memory plan and the operator list are in the file. The runtime only needs the kernels that the file names."
  - "A delegate is not automatically faster. For the tiny digit net the plain kernels won."
near:
  - { u: "inference/10_edge_and_embedded", t: "Inference: Edge and embedded", w: "The devices at the other end." }
  - { u: "chips/17_npus_and_edge_ai", t: "Chips: NPUs", w: "What a delegate hands the work to." }
  - { u: "vision/36_deployment", t: "Vision: Deployment", w: "Camera models on phones." }
quiz:
  - { q: "What does a partitioner do?", a: "It walks through the graph, marks the nodes its backend supports, and groups neighbours into the largest possible pieces. Each piece is compiled by the backend and replaced by one call." }
  - { q: "Why is there no `malloc` during execution?", a: "All tensors have a planned address in blocks that the application reserved beforehand. That makes the run time predictable and works on chips that have no operating system." }
  - { q: "Two delegate calls with one unsupported operator in between: why can this be slower than no delegate at all?", a: "Each boundary may mean copying data, changing the layout and waking another processor. If the pieces are small, this costs more than the faster kernels save." }
ten: |
  You are going on a camping trip. At home you have a whole kitchen. For the rucksack you plan each meal beforehand, pack exactly the spices you need, already measured, and one single pot. By the fire you only follow the note.

  A phone is such a rucksack. ExecuTorch does the planning at home on the big computer, so that the small one does not have to think any more.
try: "Pack for one day outside with only a small bag. For everything you put in, say when you will use it. What did you leave out because you could not say?"
src: [et-docs, et-10, et-memory, xnnpack, pt-export, et-backends]
---

```python
import torch, net
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

m = net.load(); x, y, xt, yt = net.digits()
program = torch.export.export(m, (xt[:1],))

plain = to_edge_transform_and_lower(program).to_executorch()
print("needs:", [o.name.removeprefix("aten::") for o in plain.executorch_program.execution_plan[0].operators])

edge = to_edge_transform_and_lower(program, partitioner=[XnnpackPartitioner()])
print("with XNNPACK:", [str(n.target).split(".")[-2 if "aten" in str(n.target) else -1] for n in edge.exported_program().graph.nodes if n.op == "call_function"])
lowered = edge.to_executorch()
open("digits.pte", "wb").write(lowered.buffer)
print(len(plain.buffer), "and", len(lowered.buffer), "bytes, starting with", lowered.buffer[4:8])
```
```text
needs: ['convolution', '_native_batch_norm_legit_no_training', 'relu', '_adaptive_avg_pool2d', 'permute_copy', 'addmm']
with XNNPACK: ['executorch_call_delegate', '<built-in function getitem>', '_adaptive_avg_pool2d', 'executorch_call_delegate', '<built-in function getitem>']
14328 and 15272 bytes, starting with b'ET12'
```

The first list is the shopping list for the device: six kernels, and the runtime can be built with exactly these. In the second version XNNPACK has taken two pieces of the graph. Between them remains the pooling layer, for which it has no matching kernel.

<figure class="plate" data-fig="partition"><figcaption><b>A graph in pieces.</b> Coloured pieces run in the delegate. Every change of colour is a border that data has to cross.</figcaption></figure>

## Running it

```python
import torch, net
from executorch.exir import to_edge_transform_and_lower
from executorch.runtime import Runtime

m = net.load(); x, y, xt, yt = net.digits()
buffer = to_edge_transform_and_lower(torch.export.export(m, (xt[:1],))).to_executorch().buffer
method = Runtime.get().load_program(buffer).load_method("forward")
right = sum(int(method.execute([xt[i:i + 1]])[0].argmax()) == int(yt[i]) for i in range(360))
print(right, "of 360 right, without a single PyTorch operator")
```
```text
356 of 360 right, without a single PyTorch operator
```

These Python bindings are for testing. On a phone, a few lines of C++, Kotlin or Swift do the same.

## Which delegate?

| Target | Delegate | Remarks |
| --- | --- | --- |
| Any Arm or x86 processor | XNNPACK | the default, float and int8 |
| iPhone, Mac | Core ML, or MLX on Macs | the Neural Engine is reached through Core ML |
| Snapdragon | Qualcomm AI Engine | needs Qualcomm's SDK and a model per chip generation |
| Android graphics | Vulkan | production-ready since ExecuTorch 1.0 |
| Microcontrollers with Ethos-U | Arm | int8 only, lowered through TOSA |
| Intel | OpenVINO | processor, graphics and NPU |

<div class="lab" data-lab="partlab"></div>

<details class="walk" id="walk-partition" data-walk="net/partition"><summary>Graph partitioning: which processor runs which layer</summary></details>

## The surprise

On the server that built this guide, the version with XNNPACK took 90 microseconds per digit and the plain one 51. XNNPACK is an excellent library, and the net is far too small for it: each call prepares threads and buffers, and there are two calls. With a MobileNet the plain kernels, which are written to be readable, lose by a factor of ten or more. The lesson stays the same. A delegate has a **fixed price per border** and a **gain per multiplication**.

<div class="note" markdown="1">
**Versions.** The examples ran with ExecuTorch 1.6.0 and PyTorch 2.16. The package asks for PyTorch 2.15, and that is what you should install in production. It is common that ExecuTorch follows a PyTorch release by some weeks.
</div>

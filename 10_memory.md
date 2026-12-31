---
title: Memory and layout
dek: In a fixed graph the compiler knows when every tensor is born and when it is last used. It can place all of them before the first run, and let them share space.
sum:
  - "**Memory planning** gives each tensor an address in one large block. Two tensors may overlap if they never live at the same time."
  - "The digit net makes 24.9 KB of intermediate results and gets by with a block of 14.3 KB."
  - "**Layout** is the order in which numbers lie in memory. Channels first (NCHW) or last (NHWC) can change the speed several times over."
  - "On small devices the largest pair of neighbouring tensors decides whether a model fits, not its number of weights."
near:
  - { u: "vectorization/07_memory_layout", t: "Vectorization: Getting the numbers on board", w: "Layouts, strides and why the order matters." }
  - { u: "chips/11_memory_wall_and_bandwidth", t: "Chips: The memory wall", w: "Why moving a number costs more than using it." }
  - { u: "hardware/08_memory_on_the_die", t: "Hardware: Memory on the die", w: "What the block looks like on a chip." }
quiz:
  - { q: "What is the lifetime of a tensor?", a: "The time from the operation that writes it to the last operation that reads it. Outside of that its memory is free for others." }
  - { q: "A model has 100 KB of weights and does not fit on a microcontroller with 1 MB of flash and 256 KB of RAM. How can that be?", a: "The weights go into flash. The RAM has to hold the activations, and one early layer with a high resolution may need more than 256 KB for its input and output together." }
  - { q: "Why does a skip connection cost memory?", a: "It keeps a tensor alive across all the layers it skips, so nothing else can use that space." }
ten: |
  You are cooking in a tiny kitchen with room for three bowls. The recipe uses eight bowls. That is no problem if you think ahead: once the eggs are in the dough, the egg bowl is free and can take the cream.

  Before you begin, you go through the recipe and note for each bowl from when to when you need it. Then you see how many you really need at the same time. A model does this with all its results before it starts.
try: "Lay out your clothes for a week in a drawer that is too small. What can go on top of what, because you need it at different times? Draw it as bars, one per piece."
src: [et-memory, pt-export, xnnpack, tflm-paper, mcunet, ort-docs]
---

```python
import torch, net
from executorch.exir import to_edge

program = to_edge(torch.export.export(net.load(), (torch.randn(1, 1, 8, 8),))).to_executorch()
plan = program.executorch_program.execution_plan[0]
seen = {}
for v in plan.values:
    t = v.val
    if type(t).__name__ == "Tensor" and t.allocation_info and 0 not in t.sizes:
        n = 4 * torch.Size(t.sizes).numel(); at = t.allocation_info.memory_offset_low
        seen[(tuple(t.sizes), at)] = n
for (shape, at), n in seen.items(): print(f"{str(shape):16} {n:6} bytes at {at:6}")
print("sum of all tensors:", sum(seen.values()), "bytes.  planned block:", plan.non_const_buffer_sizes[1], "bytes")
```
```text
(1, 1, 8, 8)        256 bytes at      0
(1, 16, 8, 8)      4096 bytes at  10240
(1, 16, 8, 8)      4096 bytes at   4096
(1, 16, 8, 8)      4096 bytes at      0
(1, 16, 4, 4)      1024 bytes at  10240
(1, 256)           1024 bytes at  10240
(256, 10)         10240 bytes at      0
(1, 10)              40 bytes at  11264
sum of all tensors: 24872 bytes.  planned block: 14336 bytes
```

ExecuTorch writes the address of every tensor into the file. On the device nobody calls `malloc`: one block is reserved, and each kernel knows where to read and write. That saves time, and it makes sure that the program does not run out of memory after three weeks.

## Bars that may not overlap

<figure class="plate" data-fig="life"><figcaption><b>Memory over time for the digit net.</b> Each box is a tensor: its width is its lifetime, its height its size. The planner slides the boxes as low as they will go.</figcaption></figure>

Finding the best arrangement is hard in general, so compilers use a simple rule: the largest tensor first, each at the lowest free address. That is nearly always good enough.

<div class="lab" data-lab="tetris"></div>

<details class="walk" id="walk-memplan" data-walk="net/memplan"><summary>Memory planning: tensors take turns in one arena</summary></details>

## The order of the numbers

The same picture can be stored colour by colour or dot by dot.

<figure class="plate" data-fig="layout"><figcaption><b>Channels first and channels last</b> for a picture of 2 × 3 dots with three colours. The numbers are the same, their order in memory is not.</figcaption></figure>

```python
# timed
import time, torch
torch.set_num_threads(1)

conv = torch.nn.Conv2d(64, 64, 3, padding=1, groups=64).eval()       # one small filter per channel
x = torch.randn(1, 64, 112, 112)
def clock(f, a):
    with torch.inference_mode():
        for _ in range(5): f(a)
        t = [0.0] * 30
        for i in range(30): s = time.perf_counter(); f(a); t[i] = time.perf_counter() - s
    return sorted(t)[15] * 1e3
print(f"channels first {clock(conv, x):.2f} ms")
print(f"channels last  {clock(conv.to(memory_format=torch.channels_last), x.to(memory_format=torch.channels_last)):.2f} ms")
```
```text
channels first 1.65 ms
channels last  0.40 ms
```

Which one wins depends on the kernel and the chip. PyTorch and ONNX use channels first. TensorFlow Lite, XNNPACK and most NPUs use channels last. A runtime that has to switch inserts **transposes**, and if they appear in the middle of a net, they cost time without computing anything. When a profile is full of `Transpose`, the layout was chosen badly or one operator in the middle does not support it.

<details class="walk" id="walk-layout" data-walk="net/layout"><summary>Layout transforms: put together what is used together</summary></details>

## When it does not fit

1. **Look for the peak.** Which two or three tensors are alive at that moment? Usually it is an early layer with a high resolution.
2. **Lower the input resolution.** Memory falls with the square.
3. **Compute the first layers in tiles.** Each patch of the image goes through several layers before the next one begins.
4. **Shorten the skips** or shrink their channels.
5. **Quantize the activations.** One byte instead of four, everywhere.

<details class="walk" id="walk-patchinf" data-walk="net/patchinf"><summary>Patch-based inference: run the first layers piece by piece</summary></details>

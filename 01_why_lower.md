---
title: Why lower a model
dek: A model in Python is a program that builds a calculation while it runs. To run it fast, small, or on a device without Python, you need the calculation itself.
sum:
  - "**Lowering** means rewriting a model step by step, from general and readable to specific and fast. Each step gives up some freedom and gains some knowledge."
  - "The net of this guide takes 52 microseconds per digit in PyTorch and 13 in ONNX Runtime, on the same processor thread, with the same answers."
  - "Four reasons to export: speed, size, a device without Python, and a fixed artifact that can be tested and signed."
  - "Do not export for its own sake. Research code, large language models in an engine, and anything that changes weekly are often better left where they are."
near:
  - { u: "inference/11_compiler_stack", t: "Inference: The compiler stack", w: "The same ladder with the compilers side by side." }
  - { u: "model-optimization/18_graph_optimization", t: "Model Optimization: Graph optimization", w: "What a graph makes possible." }
  - { u: "pytorch-essentials/18_deployment", t: "PyTorch: Out of the notebook", w: "The short version of this guide." }
quiz:
  - { q: "Why can a compiler not simply speed up the Python file?", a: "Python decides at run time what each line means. The same `x + y` may add numbers, tensors or strings, and any function may be replaced while the program runs. A graph has settled all of that." }
  - { q: "Your service spends 3 ms in the model and 40 ms fetching data. Should you export?", a: "Not for speed. Even an infinitely fast model saves only 3 of 43 ms. Fix the data first." }
  - { q: "Name one thing you lose when you export.", a: "Flexibility: control flow on data, printing, changing the code. Some training behaviour too. You also take on a second artifact that has to be kept in step with the first." }
ten: |
  You want to send your grandmother's cake to a friend. You could send your grandmother. She knows everything, but she is a whole person: she needs a seat on the train, a bed and a kitchen.

  Or you send the recipe. It is a sheet of paper, and anybody with an oven can bake from it. You have to write it down so clearly that nobody needs to ask her anything. This book is about writing recipes for computers.
try: "Write down how you tie your shoes, for someone who has never seen a shoe. Which step did you nearly forget because your hands know it by themselves?"
src: [pt-export, pt-216, ort-docs, onnx-spec, relay-paper]
---

```python
import time, torch, net

m = net.load()
print(m)
x, y, xt, yt = net.digits()
print("parameters", sum(p.numel() for p in m.parameters()), "  accuracy", round((m(xt).argmax(1) == yt).float().mean().item(), 4))
```
```text
DigitNet(
  (conv): Conv2d(1, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
  (bn): BatchNorm2d(16, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (pool): AdaptiveAvgPool2d(output_size=4)
  (fc): Linear(in_features=256, out_features=10, bias=True)
)
parameters 2746   accuracy 0.9889
```

This small net will ride down through the whole guide. It reads digits of 8 by 8 dots and has 2,746 numbers. Every chapter shows what it looks like one floor lower.

## What happens when Python runs a model

For each layer, PyTorch reads a line of Python, looks up the module, checks types and shapes, picks a kernel for the device, allocates memory and starts the kernel. For large layers the kernel dominates and nobody notices the rest. For small ones it is the other way round.

<figure class="plate" data-fig="speed"><figcaption><b>One digit, one thread, eight routes.</b> Median of 400 runs, recorded for this guide. The net is so small that most of the time is overhead, so read this as a comparison of overheads. With a large net the bars would lie much closer together.</figcaption></figure>

All eight give the same 98.9 percent on 360 test digits. Two results are surprising, and later chapters explain them: the int8 version is *slower* here than the float version, and one runtime with a famous kernel library is slower than its own plain C++ kernels. **Measure your own model on your own device.** Nothing else in this guide is as important.

## The floors

<figure class="plate" data-fig="floors"><figcaption><b>From the top floor to the ground.</b> Each floor knows more about the machine and less about your code.</figcaption></figure>

Going down is called **lowering**. On each floor the model is written in a different language, called an **intermediate representation**, or IR. High up, one line says *batch normalization*. Further down it says *multiply and add*. At the bottom it says *load sixteen floats into register 3*. You can stop and look on every floor, and when something is wrong, the first question is always: on which floor did it go wrong?

## Is it worth it?

<div class="lab" data-lab="worth"></div>

| Reason | Typical gain | Question to ask first |
| --- | --- | --- |
| Speed | 1.2 to 5 times | Is the model really the slow part? |
| No Python | PyTorch takes hundreds of megabytes, a runtime a few | Does the device leave you a choice? |
| Size | Four times with int8 | Is storage or memory the limit? |
| A fixed artifact | Same file in test and production | Who decides when it is replaced? |

There are good reasons not to. Research code changes every day. `torch.compile` gives much of the speed without leaving Python. And large language models usually go into an [engine](./16_llms.md) that brings its own code and reads only the weights.

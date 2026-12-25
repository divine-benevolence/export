---
title: Export
permalink: /
wide: true
bodyclass: is-home no-terms
---
<section class="ho wide">
<div class="ho-t">
<h1>Going down.</h1>
<p>A model starts as a Python program on the top floor. On the ground floor it is a few loops of machine code. Take the lift with one small net and look at it on every floor in between. All of these listings are real.</p>
</div>
<div class="deck" id="lift"><noscript><p>The lift needs JavaScript. The rest of the guide reads fine without it.</p></noscript></div>
</section>
<div class="go2 wide"><a href="big_picture.html">The whole way down in fifteen pictures</a><a class="q" href="video.html">Watch the film</a><a class="q" href="table.html">The periodic table of export</a></div>
{% include index.html %}

## What you can rely on

One net goes through the whole guide: a convolutional net with 2,746 numbers that reads digits. It was exported, quantized, compiled and run with every tool whose output is shown, in December 2026, on PyTorch 2.16. That matters, because this version **removed TorchScript**. Most instructions on the web still begin with `torch.jit.trace`, and they no longer run.

TensorRT is the exception: no graphics card was available, so that chapter follows the documentation and says so. Speeds were measured on one processor thread and are only meant for comparison with each other.

```bash
pip install torch onnx onnxscript onnxruntime scikit-learn
```

## Where to begin

If exporting is new to you, take the [Big Picture](./big_picture.md) and then chapters 1 to 5. If you have a device in mind, look at [Which route?](./a_which_route.md) first. If something fails right now, go to the [error messages](./b_errors.md).

The neighbours: [Quantization](https://divine-benevolence.github.io/quantization/) for the numbers in the graph, [Inference](https://divine-benevolence.github.io/inference/) for what happens around the model, [Chips](https://divine-benevolence.github.io/chips/) and [Hardware Engineering](https://divine-benevolence.github.io/hardware/) for what lies under the ground floor, [JAX Essentials](https://divine-benevolence.github.io/jax-essentials/) for the other road to StableHLO.

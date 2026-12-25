---
title: MLIR and StableHLO
dek: Between an operator list and machine code lie several floors, and most compilers now build them with the same kit. MLIR lets many small languages live in one file and be lowered one at a time.
sum:
  - "**MLIR** is not a language but a way to define languages, called **dialects**, that share syntax, tools and passes."
  - "A lowering replaces operations of one dialect by operations of the next: `torch`, `stablehlo` or `tosa`, `linalg`, `scf`, `llvm`."
  - "**StableHLO** and **TOSA** are the usual meeting points: small, specified, versioned."
  - "At the `linalg` floor an operation finally becomes a loop with a body, and that is where fusion and tiling happen."
near:
  - { u: "jax-essentials/12_xla", t: "JAX: XLA and StableHLO", w: "The same dialect, reached from JAX." }
  - { u: "chips/06_languages_and_nomenclature", t: "Chips: Names for every layer", w: "The floors below, down to transistors." }
  - { u: "inference/11_compiler_stack", t: "Inference: The compiler stack", w: "Which products are built on MLIR." }
quiz:
  - { q: "What does it mean that MLIR is multi-level?", a: "Operations of different abstraction can stand side by side in one program. A lowering can convert some of them and leave the others for a later step." }
  - { q: "Why have StableHLO and TOSA, when there is already ATen?", a: "They belong to no framework, are specified in writing with exact behaviour, and change under a versioning promise. A chip maker can build against them for years." }
  - { q: "In a `linalg.generic`, what do the indexing maps say?", a: "Which element of each tensor belongs to a given step of the loop. From them the compiler can see that two loops fit together, or how to cut one into tiles." }
ten: |
  A message has to go from a professor to a small child. The professor writes it for a teacher. The teacher says it more simply for an older sister, and she explains it to the child with pictures.

  Nobody could make the big jump alone. But each small step is easy, and at each one you can check whether the message is still right. Computers use such chains of translators, and MLIR is the school in which the translators learned.
try: "Explain what a rainbow is to an adult, then to a friend, then to a four-year-old. What did you leave out at each step? What did you have to add?"
src: [mlir-paper, mlir-docs, stablehlo-spec, tosa, torch-mlir, linalg]
---

Take two operations, a ReLU and a multiplication by two, and walk down the stairs. Every listing on this page is the real output of `torch-mlir`.

```python
import torch
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

class Tiny(torch.nn.Module):
    def forward(self, x): return torch.relu(x) * 2

program = torch.export.export(Tiny(), (torch.ones(4),))
print(fx.export_and_import(program, output_type=OutputType.TORCH))
```
```text
module {
  func.func @main(%arg0: !torch.vtensor<[4],f32>) -> !torch.vtensor<[4],f32> {
    %int2 = torch.constant.int 2
    %0 = torch.aten.relu %arg0 : !torch.vtensor<[4],f32> -> !torch.vtensor<[4],f32>
    %1 = torch.aten.mul.Scalar %0, %int2 : !torch.vtensor<[4],f32>, !torch.int -> !torch.vtensor<[4],f32>
    return %1 : !torch.vtensor<[4],f32>
  }
}
```

This is the `torch` dialect. It repeats the exported graph, one line per operator. Everything after a colon is a type. The sign `%` marks a value, which is written once and never changed.

## Down to StableHLO

```python
import torch
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

class Tiny(torch.nn.Module):
    def forward(self, x): return torch.relu(x) * 2

print(fx.export_and_import(torch.export.export(Tiny(), (torch.ones(4),)), output_type=OutputType.STABLEHLO))
```
```text
module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<4xf32>
    %cst_0 = arith.constant dense<2> : tensor<1xi64>
    %0 = stablehlo.maximum %arg0, %cst : tensor<4xf32>
    %1 = stablehlo.convert %cst_0 : (tensor<1xi64>) -> tensor<1xf32>
    %2 = stablehlo.reshape %1 : (tensor<1xf32>) -> tensor<f32>
    %3 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<4xf32>
    %4 = stablehlo.multiply %0, %3 : tensor<4xf32>
    return %4 : tensor<4xf32>
  }
}
```

There is no ReLU any more. StableHLO has about a hundred operations, and ReLU is `maximum` with zero. The number 2 has become a tensor of four twos: this language does not broadcast silently, so every shape is visible.

**TOSA** plays the same role in the world of embedded chips. There ReLU becomes a `clamp`:

```python
import torch
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

class Tiny(torch.nn.Module):
    def forward(self, x): return torch.relu(x) * 2

print(fx.export_and_import(torch.export.export(Tiny(), (torch.ones(4),)), output_type=OutputType.TOSA))
```
```text
module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = tosa.const  values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %1 = tosa.const  values(dense<2.000000e+00> : tensor<1xf32>) : () -> tensor<1xf32>
    %2 = tosa.clamp %arg0 min_val(0.000000e+00 : f32) max_val(3.40282347E+38 : f32) : (tensor<4xf32>) -> tensor<4xf32>
    %3 = tosa.mul %2, %1, %0 : (tensor<4xf32>, tensor<1xf32>, tensor<1xi8>) -> tensor<4xf32>
    return %3 : tensor<4xf32>
  }
}
```

## Down to loops

```python
import torch
from torch_mlir import fx
from torch_mlir.compiler_utils import OutputType

class Tiny(torch.nn.Module):
    def forward(self, x): return torch.relu(x) * 2

print(fx.export_and_import(torch.export.export(Tiny(), (torch.ones(4),)), output_type=OutputType.LINALG_ON_TENSORS))
```
```text
#map = affine_map<(d0) -> (d0)>
module {
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %cst = arith.constant 0.000000e+00 : f32
    %cst_0 = arith.constant 2.000000e+00 : f32
    %0 = tensor.empty() : tensor<4xf32>
    %1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%arg0 : tensor<4xf32>) outs(%0 : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %3 = arith.cmpf ugt, %in, %cst : f32
      %4 = arith.select %3, %in, %cst : f32
      linalg.yield %4 : f32
    } -> tensor<4xf32>
    %2 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]} ins(%1 : tensor<4xf32>) outs(%0 : tensor<4xf32>) {
    ^bb0(%in: f32, %out: f32):
      %3 = arith.mulf %in, %cst_0 : f32
      linalg.yield %3 : f32
    } -> tensor<4xf32>
    return %2 : tensor<4xf32>
  }
}
```

Now each operation is a **loop with a body**. `iterator_types = ["parallel"]` says that the steps may run in any order. Both loops walk through the same indexes in the same way, so a compiler can see without knowing anything about ReLU that they fit into one. [Chapter 11](./11_codegen.md) shows the machine code that comes out.

<div class="lab" data-lab="dialects"></div>

## Who uses what

<figure class="plate" data-fig="mlirmap"><figcaption><b>Meeting points.</b> Frameworks on the left, compilers on the right. The dialects in the middle spare everyone from connecting everything with everything.</figcaption></figure>

| Dialect | Size | Home |
| --- | --- | --- |
| `torch` | as large as ATen | torch-mlir |
| `stablehlo` | about 100 operations | OpenXLA: XLA, IREE |
| `tosa` | about 80 | Arm: Ethos-U, Vulkan graph (VGF) |
| `linalg` | a handful of named ones and `generic` | IREE, many vendor compilers |
| `scf`, `affine`, `vector` | loops and vectors | everyone |
| `llvm`, `nvvm`, `spirv` | the ground floor | code generators |

<div class="note" markdown="1">
**Do you have to write this?** No. But compilers print it when something goes wrong, and an error such as `failed to legalize operation 'torch.aten.unique2'` is much friendlier once you know that *legalize* means: there is no stair from this step to the next floor.
</div>

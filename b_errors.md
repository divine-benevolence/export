---
title: Error messages
dek: The messages come from five different programs and hardly ever say what to do. This page does.
sum:
  - "First find out **which floor** is speaking: capture, conversion, optimization, loading or running."
  - "Reduce the model until one layer is left that still fails. Then the message usually makes sense."
  - "Look for the operator name and search for it together with the name of the tool."
near:
  - { u: "software/14_error_handling_and_debugging", t: "Software: Debugging", w: "Bisecting, in general." }
  - { u: "quantization/47_debugging_playbook", t: "Quantization: Debugging playbook", w: "When it runs, but wrongly." }
quiz:
  - { q: "`AttributeError: module 'torch.jit' has no attribute 'trace'`. Whose fault is it?", a: "Nobody's. The tool was written for PyTorch 2.15 or older. Look for a version of it that uses `torch.export`, or pin PyTorch." }
  - { q: "`Could not find an implementation for QLinearConv(10)`: which floor is that?", a: "Loading. The file is valid, but this build of the runtime has no kernel for this operator with these types on this device." }
ten: |
  When a machine is broken it blinks. One short, two long. That tells you nothing if you do not know the sign. So next to the machine hangs a list: one short, two long, the paper is empty.

  This page is such a list.
try: "Invent five blink signals with a torch for things you often need: come here, dinner, quiet please. Hang up the list. Does it work without it after a week?"
src: [pt-export-faq, pt-jit-removed, onnx-ops, ort-docs, torch-mlir, et-docs]
---

<figure class="plate" data-fig="speakers"><figcaption><b>Four moments, four speakers.</b> The same model can fail at each of them, and each has its own vocabulary.</figcaption></figure>

<div class="lab" data-lab="blink"></div>

## Capture

| Message | Meaning | Do |
| --- | --- | --- |
| `module 'torch.jit' has no attribute 'trace'` | TorchScript was removed in PyTorch 2.16 | update the tool, or use `torch.export` |
| `GuardOnDataDependentSymNode: Could not guard on data-dependent expression` | an `if` on the contents of a tensor | `torch.cond`, `torch.where` |
| `Constraints violated` | you called a size dynamic, and the model fixes it | the message names the line; change it, or use `Dim.AUTO` |
| `Guard failed: x.size()[0] == 2` | the program was exported for exactly this shape | export with `dynamic_shapes` |
| `Unsupported: call_function BuiltinVariable` | strict mode met Python it cannot read | use the default, non-strict mode |

## Conversion

| Message | Meaning | Do |
| --- | --- | --- |
| `No ONNX function found for <OpOverload …>` | no rule for this operator | newer opset, decompose, or `custom_translation_table` |
| `failed to legalize operation 'torch.aten.…'` | an MLIR lowering has no step for it | decompose earlier, or replace it in the model |
| `Unsupported opset` | the file is too new for the reader | export with a lower `opset_version` |
| `op … is not in Core ATen opset` | something was not decomposed | `run_decompositions()`, or allow it explicitly |

## Loading

| Message | Meaning | Do |
| --- | --- | --- |
| `Could not find an implementation for …` | valid file, no kernel for this type or device | other quantization, other provider |
| `model.onnx.data: No such file` | the weights are in a second file | ship both |
| `engine was built with a different version` | TensorRT engines are tied to version and card | build again on the target |
| `Missing operator: aten::…` in ExecuTorch | the runtime was built without this kernel | add it to the build |

## Running

| Message | Meaning | Do |
| --- | --- | --- |
| `Got invalid dimensions for input` | another shape than promised | check the batch, and channels first or last |
| `Illegal instruction` | compiled for a newer processor | lower `target-cpu` |
| no message, wrong result | preprocessing, layout, or a scale | [chapter 17](./17_parity.md) |

```python
import torch, net, onnxruntime as ort

m = net.load()
torch.onnx.export(m, (torch.randn(2, 1, 8, 8),), dynamic_shapes={"x": {0: "batch"}}, verbose=False).save("digits.onnx")
s = ort.InferenceSession("digits.onnx")
for what, a in (("channels last", torch.randn(1, 8, 8, 1)), ("float64", torch.randn(1, 1, 8, 8, dtype=torch.float64))):
    try: s.run(None, {"x": a.numpy()})
    except Exception as e: print(f"{what}: {str(e).split(': ', 1)[-1].splitlines()[0][:110]}")
```
```text
channels last: 2 : INVALID_ARGUMENT : Got invalid dimensions for input: x for the following indices
float64: 2 : INVALID_ARGUMENT : Unexpected input data type. Actual: (tensor(double)) , expected: (tensor(float))
```

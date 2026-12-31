---
title: Down to machine code
dek: On the ground floor a tensor operation becomes a loop, the loop a few instructions, and the instructions electricity. Compilers can go all the way, and often they call a hand-written kernel instead.
sum:
  - "A compiler turns loops into **vector instructions** that work on 8 or 16 numbers at once, and merges neighbouring loops first."
  - "The listing on this page is real: `relu(x) * 2` for 64 numbers became one loop of six instructions, and the multiplication by 2 became an addition."
  - "For matrix products and convolutions, runtimes use **kernel libraries** such as XNNPACK, oneDNN, KleidiAI, cuBLAS."
  - "Good compilers do both: generated code around library calls."
near:
  - { u: "vectorization/14_explicit_simd", t: "Vectorization: Writing it by hand", w: "The instructions of this page, one at a time." }
  - { u: "vectorization/13_auto_vectorization", t: "Vectorization: Asking the compiler", w: "When compilers find the vectors themselves." }
  - { u: "quantization/41_quantized_kernels", t: "Quantization: Quantized kernels", w: "An integer matrix product, instruction by instruction." }
  - { u: "nvidia/03_cuda_programming", t: "NVIDIA: CUDA", w: "The ground floor of a graphics card." }
quiz:
  - { q: "Why did the compiler replace `x * 2` by `x + x`?", a: "The result is exactly the same in floating point, and on many processors an addition is ready sooner than a multiplication or can run on more units." }
  - { q: "Why do compilers rarely generate their own matrix products?", a: "The best ones are tuned by hand for each chip: block sizes for each cache, special instructions, careful prefetching. Generated code comes close today but seldom wins." }
  - { q: "What does the option `target-cpu=native` risk?", a: "The program uses instructions of the machine that compiled it. On an older processor it stops with *illegal instruction*. For distribution compile for several levels and choose at run time." }
ten: |
  At the very bottom of the building sits a worker who understands only a few words: fetch, compare, add, put away. But he has eight arms, and he is incredibly fast.

  He does not need to know what a digit is. He gets eight numbers, does the same with all of them, and puts them back. Everything clever that the model can do consists of billions of these small movements. The art was to write the instructions so that no arm ever waits.
try: "Sort a deck of cards by colour with a friend, using all four hands. Agree beforehand who does what. How fast are you compared with one hand?"
src: [iree, llvm, xnnpack, kleidiai, linalg, goto-paper]
---

[Chapter 7](./07_mlir.md) ended with two loops, one for ReLU and one for the multiplication. The compiler IREE takes them the rest of the way. This is the `relu(x) * 2` for 64 numbers, compiled for a processor with 256-bit vectors.

```bash
cat > tiny.mlir <<'EOF'
func.func @main(%x: tensor<64xf32>) -> tensor<64xf32> {
  %zero = arith.constant 0.0 : f32
  %two = arith.constant 2.0 : f32
  %e = tensor.empty() : tensor<64xf32>
  %r = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]}
       ins(%x : tensor<64xf32>) outs(%e : tensor<64xf32>) {
    ^bb0(%in: f32, %out: f32):
      %a = arith.maximumf %in, %zero : f32
      linalg.yield %a : f32
  } -> tensor<64xf32>
  %m = linalg.generic {indexing_maps = [affine_map<(i) -> (i)>, affine_map<(i) -> (i)>], iterator_types = ["parallel"]}
       ins(%r : tensor<64xf32>) outs(%e : tensor<64xf32>) {
    ^bb0(%in: f32, %out: f32):
      %a = arith.mulf %in, %two : f32
      linalg.yield %a : f32
  } -> tensor<64xf32>
  return %m : tensor<64xf32>
}
EOF
iree-compile tiny.mlir --iree-hal-target-device=local --iree-hal-local-target-device-backends=llvm-cpu \
  --iree-llvmcpu-target-cpu=haswell --iree-hal-dump-executable-intermediates-to=out -o tiny.vmfb
grep -v '^\s*\.' out/*.s | sed -n '/^main_dispatch_0/,/retq/p' | sed -n '6,17p'
```
```text
	movq	8(%rcx), %rcx
	movq	$-8, %rdx
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	32(%rax,%rdx,4), %ymm1
	vmaxps	%ymm0, %ymm1, %ymm2
	vcmpunordps	%ymm1, %ymm1, %ymm3
	vblendvps	%ymm3, %ymm1, %ymm2, %ymm1
	vaddps	%ymm1, %ymm1, %ymm1
	vmovaps	%ymm1, 32(%rcx,%rdx,4)
	addq	$8, %rdx
	cmpq	$56, %rdx
	jb	.LBB0_1
```

Read it from the fourth line. `vmovaps` loads eight floats. `vmaxps` takes the maximum with zero for all eight at once. The next two lines handle `nan`, as the standard demands. Then `vaddps` adds the register to itself. `vmovaps` stores the result, and the last lines count and jump back.

<figure class="plate" data-fig="asm"><figcaption><b>What happened to the graph.</b> Two operations became one loop, the loop runs 8 times instead of 64, and a multiplication became an addition.</figcaption></figure>

Three optimizations are visible in a dozen lines. **Fusion**: there is only one loop, and the intermediate result never reaches memory. **Vectorization**: `ymm` registers hold eight numbers. **Strength reduction**: twice something is something plus itself.

## The kernels that people write

For a matrix product, the simple loop is a poor starting point. The numbers have to be repacked so that they arrive in the right order, cut into blocks that fit the caches, and multiplied by a tiny core routine, the **micro-kernel**, that keeps every register busy.

<div class="lab" data-lab="micro"></div>

| Library | For | Used by |
| --- | --- | --- |
| XNNPACK | Arm and x86, float and int8 | ExecuTorch, LiteRT, browsers |
| KleidiAI | newer Arm cores with SME2 | XNNPACK, llama.cpp, ONNX Runtime |
| oneDNN | Intel and AMD | PyTorch, OpenVINO |
| MLAS | many processors | ONNX Runtime |
| cuBLAS, cuDNN | NVIDIA | PyTorch, TensorRT, XLA |

## Generated or by hand?

- **Library kernels** win for large, standard operations. They exist only for the shapes and types someone thought of.
- **Generated code** wins for long chains of small operations, unusual shapes and new number formats. No library has a kernel for *your* fusion.
- **Compilers combine them.** XLA, IREE, TensorRT and `torch.compile` generate the glue and call a library for the heavy parts.

This is why the same model can be fast in one runtime and slow in another on the same chip. The graph is the same. The kernels that catch it are not.

<details class="walk" id="walk-fusion" data-walk="net/fusion"><summary>Operator fusion: one loop instead of three</summary></details>

---
title: Language models
dek: A language model is called once per token, keeps a growing memory, and changes its input length all the time. Everything that makes export pleasant is missing, and so the usual answer is different.
sum:
  - "The **KV cache** is state. In a graph it becomes a buffer with a fixed maximum length that each step writes into."
  - "Two shapes are needed: **prefill** takes the whole prompt, **decode** one token. Often they are exported as two methods of one file."
  - "On servers nobody exports. Engines such as vLLM have their own model code and read only the weights."
  - "On devices export is common: ExecuTorch, LiteRT-LM, ONNX Runtime GenAI, Core AI. Or **GGUF**, which stores weights and a description, while llama.cpp knows the architecture."
near:
  - { u: "language-modelling/17_kv_cache_mechanics", t: "Language Modelling: KV cache", w: "Shapes and sizes through a whole generation." }
  - { u: "inference/03_inference_engines", t: "Inference: Engines", w: "What engines do that a frozen graph cannot." }
  - { u: "quantization/35_gguf_part1", t: "Quantization: GGUF", w: "The other way to ship a language model, byte by byte." }
quiz:
  - { q: "Why does the exported cache have a fixed length?", a: "The memory plan needs sizes. A cache that grows by one with every token would be a new shape every time." }
  - { q: "What is lost if you export prefill and decode as one graph with a dynamic length?", a: "It works, but neither is ideal. Prefill wants large matrix products, decode wants one row with as little overhead as possible. Compilers and NPUs do better with two fixed shapes." }
  - { q: "What does a GGUF file not contain?", a: "The calculation. It has weights, hyperparameters and the tokenizer. How a layer is computed is code in llama.cpp, so a new architecture needs a new version of the program." }
ten: |
  A storyteller tells a story word by word. After each word she must remember everything she has said so far, or it will stop making sense. So she keeps notes.

  If you want to build a machine that does this, it needs a notebook. How thick should it be? If you decide on a hundred pages, the machine is easy to build, but no story can be longer. And reading a long beginning aloud is a different job from finding the next word. Many machines therefore have two arms.
try: "Tell a story in turns, one word each. After twenty words, write down what you had to remember. Was it all the words, or only some of them?"
src: [et-llm, ort-genai, gguf-spec, litert-lm, pt-export, vllm, wwdc-326]
---

## State in a stateless graph

This is a language model in miniature: one layer, 64 words, a cache for 16 tokens. It is not trained, since only the mechanics matter here.

```python
import torch
from torch import nn

class Tiny(nn.Module):
    def __init__(self, vocab=64, d=32, heads=4, length=16):
        super().__init__()
        self.emb = nn.Embedding(vocab, d); self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d); self.head = nn.Linear(d, vocab)
        self.heads, self.length = heads, length
        self.register_buffer("k", torch.zeros(1, heads, length, d // heads))
        self.register_buffer("v", torch.zeros(1, heads, length, d // heads))
    def forward(self, tokens, pos):                                  # (1, T), (T)
        x = self.emb(tokens); _, T, D = x.shape
        q, k, v = self.qkv(x).view(1, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        self.k.index_copy_(2, pos, k); self.v.index_copy_(2, pos, v)  # write into the cache
        mask = torch.arange(self.length)[None, :] <= pos[:, None]     # look only backwards
        y = nn.functional.scaled_dot_product_attention(q, self.k, self.v, attn_mask=mask)
        return self.head(x + self.o(y.transpose(1, 2).reshape(1, T, D)))

torch.manual_seed(0); m = Tiny().eval(); prompt = torch.tensor([[5, 9, 2, 7]])
decode = torch.export.export(m, (torch.tensor([[1]]), torch.tensor([0]))).run_decompositions({})
print([(s.kind.name, s.target) for s in decode.graph_signature.output_specs])

with torch.no_grad():
    full = m(prompt, torch.arange(4))                                 # all four at once
    step = decode.module()
    one = [step(prompt[:, i:i + 1], torch.tensor([i])) for i in range(4)]   # one after the other
print("one by one equals all at once:", torch.allclose(torch.cat(one, 1), full, atol=1e-5))
```
```text
[('BUFFER_MUTATION', 'k'), ('BUFFER_MUTATION', 'v'), ('USER_OUTPUT', None)]
one by one equals all at once: True
```

The signature shows it: the graph returns the new cache as `BUFFER_MUTATION`, next to the answer. The runtime writes it back. That is all the state there is, and the last line shows that it works.

<details class="walk" id="walk-kvcache" data-walk="lm/kvcache"><summary>KV cache: do not compute the past again</summary></details>

## Two shapes

<figure class="plate" data-fig="twoshapes"><figcaption><b>Prefill and decode.</b> The same weights and the same cache, called with very different shapes.</figcaption></figure>

```python
import torch
from executorch.exir import to_edge_transform_and_lower

class Step(torch.nn.Module):
    def __init__(self): super().__init__(); self.w = torch.nn.Linear(8, 8)
    def forward(self, x): return self.w(x)

m = Step().eval()
both = {"prefill": torch.export.export(m, (torch.ones(1, 128, 8),)), "decode": torch.export.export(m, (torch.ones(1, 1, 8),))}
file = to_edge_transform_and_lower(both).to_executorch()
print("methods in one file:", sorted(file.methods), " size:", len(file.buffer), "bytes")
print("weights alone:", sum(p.numel() for p in m.parameters()) * 4, "bytes")
```
```text
methods in one file: ['decode', 'prefill']  size: 3488 bytes
weights alone: 288 bytes
```

## Why servers do not do this

A server with hundreds of users needs things that a frozen graph rules out: requests that join and leave a batch in the middle, a cache cut into pages that are shared between requests, speculative decoding, one model spread over eight cards. So **vLLM**, **SGLang** and **TensorRT-LLM** contain their own implementation of each architecture and load only the `safetensors`. Lowering still happens there, but piece by piece, with `torch.compile` and hand-written kernels.

## What to use where

| Place | Route | What the file contains |
| --- | --- | --- |
| Server with GPUs | vLLM, SGLang, TensorRT-LLM | weights only |
| Laptop | llama.cpp, Ollama, MLX | GGUF or MLX: weights and a description |
| Windows | ONNX Runtime GenAI | ONNX graph, tokenizer, generation settings |
| Android | LiteRT-LM, ExecuTorch | graph with cache |
| iPhone, Mac | Core AI, MLX, ExecuTorch | graph with cache |

<div class="lab" data-lab="cache"></div>

<div class="note" markdown="1">
**The loop is yours.** Sampling, stop signs, chat templates and tokenization are not in the graph. The *GenAI* and *LM* packages exist for this reason: they wrap the loop around the exported model.
</div>

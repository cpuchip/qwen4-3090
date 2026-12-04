# Qwen4-35B-A3B on one RTX 3090

How to run [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a single 24 GB RTX 3090, and what each
setup measured. The model came out on 2026-12-03, and everything here was measured on 2026-12-04, its first full day.
Every number is from a run whose output is in [results/](results/). Predictions were written down before each run;
where one failed, this file says so.

This is a working repo: the vLLM path, the W4A16/W4A8 checkpoints and the quality comparison are still being run
(see [Next](#next)).

## The box

| | |
|---|---|
| GPU | RTX 3090, 24 GB (sm86), driver 610.57.04, PCIe 4.0 x16 |
| CPU / RAM | Threadripper PRO 3975WX (32 cores), 152 GiB DDR4-3200 in 8 channels |
| Runtime | upstream llama.cpp **b12973** (59b716523, 4 commits past "model: qwen4", #33626), CUDA 12.6 build, sm86 |
| Model | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) at 13973011 |

Files used, checked against Hugging Face's LFS sha256:

| File | Size | sha256 |
|---|---|---|
| Qwen4-35B-A3B-Q4_K_M.gguf | 36,007,915,136 B | 064e8f1c…197dea |
| Qwen4-35B-A3B-Q8_0.gguf | 59,402,710,432 B | 346e6363…7d23b0 |
| mtp-Qwen4-35B-A3B-Q4_K_M.gguf | 1,288,913,120 B | f77f3514…e54330 |
| RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors (cb9d9b2) | 790,326,352 B | 50dd263e…3dc9d |

What fits where. The 20B n-gram table (`per_layer_token_embd`) is read lazily from disk by default
(`--lazy-mode auto`), so it never needs VRAM:

| | Q4_K_M | Q8_0 |
|---|---|---|
| routed experts | 18.16 GiB (≈0.45 per layer) | 31.88 GiB (0.797 per layer) |
| everything else | 2.25 GiB | 3.17 GiB |
| n-gram table (lazy) | 13.11 GiB | 20.27 GiB |

Only 10 of the 40 layers keep full attention (QSA), with 2 KV heads, so the cache is small: about **13.6 KB per
token at q8_0**, including QSA's indexer cache.

## Recipes

All use `scripts/serve.sh` (set `LLAMA_DIR` to the llama.cpp build folder and `MODELS` to your model folder). Decode
numbers are medians of 8 requests (4 prompts × 2 seeds, thinking on, T 1.0 / top_p 0.95 / top_k 20, 1,024 tokens),
unless a row says otherwise.

### 1. Fast: everything on the card (up to about 128K context)

```bash
serve.sh fast -ngl all -c 8192 -fa on
```

- 21,370 MiB at 8K. `llama-bench` tg128 **133.82 ± 0.07 tok/s**, pp512 **4,045 tok/s**. Chat decode 126.3 tok/s.
- Add `-ctk q8_0 -ctv q8_0` for long windows: 131,072 tokens fit with everything on the card (23,294 MiB); 196,608
  doesn't.
- Answers checked: "Paris", "391" (17 × 23) and a correct `s[::-1]` function.

### 2. One user, faster: speculative decoding

| Setup | tok/s | vs. none | accepted/drafted | tokens per verify |
|---|---|---|---|---|
| none | 126.3 | 1.00x | | 1 |
| MTP (`-md mtp-…Q4_K_M.gguf --spec-type draft-mtp --spec-draft-n-max 3`) | 146.5 | 1.16x | 0.403 | 2.21 |
| DFlash2, n-max 7 (llama.cpp's documented setting) | 133.0 | 1.05x | 0.205 | 2.43 |
| **DFlash2, n-max 4** (`--spec-type draft-dflash2 --spec-draft-n-max 4`) | **155.3** | **1.23x** | 0.350 | 2.40 |

**MTP's draft length matters: use n-max 1 or 2, not 3.** Measured later the same day, with its own no-spec control:

| MTP `--spec-draft-n-max` | tok/s | vs. none | accepted/drafted | tokens per verify |
|---|---|---|---|---|
| none | 123.9 | 1.00x | | 1 |
| **1** | **160.8** | **1.30x** | 0.777 | 1.78 |
| **2** | **159.9** | **1.29x** | 0.571 | 2.14 |
| 3 | 144.7 | 1.17x | 0.403 | 2.21 |

At n-max 1 or 2, MTP is the fastest single-user setting we measured (1.29-1.30x, against DFlash2 n-max 4's 1.23x),
and it needs no conversion. Unsloth recommends 2. Our acceptance is lower than Unsloth's at every length (0.89 / 0.68
/ about 0.5), because this workload samples at T 1.0 with thinking on, while theirs was greedy with thinking off.
Fixed seeds replay, so each row is one cohort of 8 requests; read gaps under about 10% as noise.

- DFlash2 at n-max 7 helps math (about 1.6x) and code, but drafting is wasted on prose and explanations: they ran
  *slower* than no speculation. n-max 4 keeps every prompt at or above the no-draft speed.
- Probabilistic draft sampling (`--spec-draft-sampling probabilistic`) didn't help: 1.03x.
- Greedy requests reach 3.39 tokens per step on code and 3.60 on math. RadixArk reports 4.93 (HumanEval) and 5.80
  (GSM8K) with its NVFP4 target in SGLang. **The Q8_0 target accepts the same as Q4_K_M** (2.59 against 2.60
  pooled), so quantization isn't the gap.

### 3. Edits and agents: add n-gram lookup

When the answer repeats its input (code edits, quoting, agent loops), drafting from the context itself is the big win:

```bash
serve.sh edit -ngl all -c 16384 -fa on -md DFlash2.gguf --spec-type draft-dflash2,ngram-mod --spec-draft-n-max 4
```

Rewriting a 130-line Python file with a comment above every function (`scripts/editbench.py`, 4 requests):

| Setup | tok/s per request |
|---|---|
| none | 123 / 118 / 112 / 101 |
| DFlash2 n-max 4 | 134 / 120 / 143 / 128 |
| **DFlash2 n-max 4 + ngram-mod** | **220 / 471 / 268 / 515** (accept 0.64-0.84) |

It costs about 14% on open-ended prompts (125.9 against 146.9 under the same CPU load), so switch it per workload.
This is the llama.cpp version of HyperQwen's `LOOKUP=1`.

### 4. Many users at once

```bash
serve.sh multi -ngl all -c 32768 -np 4 -fa on      # 4 slots of 8K
```

Aggregate decode over 512-token answers (`scripts/concbench.py`):

| Streams | none | MTP n-max 3 | DFlash2 n-max 4 |
|---|---|---|---|
| 1 | 119.9 | 125.8 | 136.6 |
| 2 | 201.0 | 179.2 | 180.6 |
| 3 | 243.5 | 221.6 | 222.6 |
| 4 | **282.9** (74.9 per stream) | 234.5 | 196.3 |

**Turn speculation off when serving more than one stream.** It loses from 2 streams up, and DFlash2 is 31% behind
at 4.

### 5. Long context: move experts to system RAM

| Window (q8_0 K/V) | `--n-cpu-moe` | VRAM |
|---|---|---|
| 128K | 0 | 23,294 MiB |
| 256K | 4 | 23,528 MiB |
| 512K | 16 | 22,578 MiB (12 doesn't fit) |
| 1M | 36 | 22,146 MiB (32 fits at 24,006 MiB, too tight for long reads) |

```bash
serve.sh long -ngl all --n-cpu-moe 40 -c 1048576 -ctk q8_0 -ctv q8_0 -fa on --fit off -b 1024 -ub 1024
```

- The full 1,048,576 window loads at 20,154 MiB with all experts in RAM. KV is 10,880 MiB, plus 2,720 MiB for the
  indexer.
- **Needle test:** a 982,231-token prompt (271 llama.cpp source files) with one made-up sentence at 11.7% depth.
  The answer was exact (`7319-ALPHA-4826`). Reading took 25.3 min (645.8 tok/s); decode at that depth was 10.7 tok/s.
- Use `-ub 1024`, not 2048, at 1M: at 2048 the compute buffer outgrew the card at 860K tokens (cudaMalloc OOM).
- With all experts in RAM and a short context: tg128 36.13 tok/s, pp512 623.

### 6. Q8_0 (near-lossless) with the MoE expert cache

Q8_0 needs about 35 GiB resident, so it can't sit on the card. llama.cpp's `--moe-cache-mib` keeps the hot experts
in VRAM; this is the same idea as codacus's cache, which we ran on Qwen3.8-Flash-Next:

```bash
MODEL=…/Qwen4-35B-A3B-Q8_0.gguf serve.sh q8 -ngl all --n-cpu-moe 40 --moe-cache-mib 20000 -c 8192 -fa on --fit off
```

| Setup | tok/s |
|---|---|
| fixed split: `--n-cpu-moe 16`, no cache | 53.4 |
| `--n-cpu-moe 24` + 6,000 MiB cache | 55.7 |
| `--n-cpu-moe 40` + 18,000 MiB cache | 70.0 |
| **`--n-cpu-moe 40` + 20,000 MiB cache, warm** | **79.1** (75.5-86.3) |

The cache warms up over the first requests. These runs had a compile job beside them (load 12-33), and speeds were
flat across that range. A full compile at load 50+ made CPU-expert decode collapse, so run this on a quiet box.

## Quality

HyperQwen's quality battery (GSM8K, IFBench, perplexity), run the same way here. GSM8K is the first 200 test
questions, greedy, thinking off, 768 tokens ([scripts/quality_gsm8k.py](scripts/quality_gsm8k.py)).

| Model / setup | GSM8K (200) |
|---|---|
| **Qwen4-35B-A3B Q4_K_M**, llama.cpp b12973, q8_0 K/V, 4 slots | **97.0%** (194/200, 183 tokens on average) |
| **Qwen4-35B-A3B NVFP4** (RadixArk), vLLM PR #71659 | **98.5%** (197/200; paired with Q4_K_M: 3 vs 0, not significant) |
| Qwen3.8-27B, HyperQwen W4A16 stack (its README) | 96.5% |

Perplexity, HyperQwen's windows (40 × 1,200 characters each of wikitext-2, Danish fineweb-2, Python source;
[scripts/quality_ppl.py](scripts/quality_ppl.py)), through vLLM's `prompt_logprobs`:

| Checkpoint / MoE kernel | en | da | code* | all |
|---|---|---|---|---|
| NVFP4 (RadixArk), Marlin FP4 weight-only | 11.17 | 18.79 | 4.95 | 10.98 |
| W4A16 (Tech2wild, int4 g32), Marlin | 11.18 | 19.08 | 4.93 | 11.04 |
| W4A16 (same), Humming | 11.15 | 18.96 | 4.93 | 11.00 |
| **W4A8** (same, Humming, int8 activations) | 11.21 | 18.98 | 4.93 | 11.03 (+0.26% vs Humming W4A16) |
| Qwen3.8-27B, HyperQwen W4A16 (its docs) | 10.68 | 10.85 | 3.05* | 8.04 |

\*Code windows come from each vLLM version's own `v1/core` source, so code doesn't compare across reports. On
English Qwen4 is about level with the 27B; on Danish it's much weaker.

### Competition math (T76 protocol)

400 problems from a fixed held-out split of DeepScaleR-Preview (agentica-org; our seed-76 sample), thinking on,
temperature 0.6, top-p 0.95, top-k 20, seed = the problem's id, a 16,384-token budget. Answers are graded with
math-verify 0.9.0. An answer is "open" when the budget ran out before any answer text. Qwen4 ran as Q4_K_M on
llama.cpp b12973, 4 slots, q8_0 K/V, all on the card (65.5 tok/s median decode per request, 4 at once).

| Model | Correct (of 400) | Open | Paired with Qwen4 (only Qwen4 right / only the other right) |
|---|---|---|---|
| **Qwen4-35B-A3B Q4_K_M** | **282** (70.5%) | 25 | |
| Qwen3.8-Flash-Next | 272 | 46 | 28 / 18, sign test p 0.18 (not significant) |
| Qwen3.8-27B, boot 1 | 255 | 63 | 42 / 15, p 0.0005 |
| Qwen3.8-27B, boot 2 | 254 | 63 | 45 / 17, p 0.0005 |

The predictions were written down before the run: 250-300 correct and at most 63 open. Both held. Qwen4 thinks
less: the median finished answer used 1,022 tokens, thinking included. The raw answers are in
[results/2026-12-04/t76-llamacpp-q4km.jsonl](results/2026-12-04/t76-llamacpp-q4km.jsonl); the comparison runs
come from our earlier private runs and aren't included.

### Instruction following (IFBench)

AllenAI's IFBench (300 prompts, data and grader at commit 36e538d6, graded offline), thinking at the template's
default effort (high), the model card's thinking-mode sampling (T 1.0, top-p 0.95, top-k 20), seed = the line,
16,384 tokens ([scripts/ifbench_generate.py](scripts/ifbench_generate.py)). Same server as T76.

| | prompt-level | instruction-level |
|---|---|---|
| **Qwen4-35B-A3B Q4_K_M, strict** | **39.0** (117/300) | 42.4 |
| Qwen4-35B-A3B Q4_K_M, loose | 48.0 | 50.6 |
| Qwen3.8-27B, HyperQwen W4A16 stack, strict (its docs; xhigh effort, an older IFBench commit) | 78.3 | 79.9 |

Qwen4 is far behind the 27B here, the reverse of the math result. What we checked:

- **The failures are real.** In the keyword-count prompts the answers miss the exact count by one or two (4 uses
  where 5 were asked for). The grader isn't misreading them.
- **The token budget doesn't explain it.** 32 answers spent all 16,384 tokens thinking and gave no answer; 6 more
  were cut off. Even if all 32 had passed, the score would be 49.7%. The model card recommends far longer budgets
  (262,144 reasoning tokens), so this run understates Qwen4 a little.
- **It depends on the kind of constraint.** The file runs in category order. Prompts 0-99 (counting and format)
  pass 56%, 100-199 (format, ratios, sentences) 43%, and 200-299 (mostly word-level constraints) 18%, with 20 of
  the 32 empty answers there.
- **Effort doesn't explain it either.** HyperQwen ran the 27B at its default, xhigh; Qwen4's default is high. We
  re-ran prompts 0-99 at xhigh (`--effort xhigh`, same seeds): 54% strict against high's 56% on the same prompts
  (9 prompts only xhigh got right, 11 only high, sign test p 0.82). On these prompts xhigh doesn't make Qwen4
  think longer (3,641 tokens per answer on average against 3,715).

Qwen's own benchmark chart for Qwen4 doesn't include IFBench, so there's no vendor number to compare. The raw
responses, per-prompt metadata and the grader's report are in [results/2026-12-04/](results/2026-12-04/).

## DFlash2 for llama.cpp: converting the drafter

RadixArk publishes the drafter for SGLang only (one BF16 safetensors file). llama.cpp b12973 converts DFlash2
drafters with `convert_hf_to_gguf.py <draft> --target-model-dir <target>`, but for a Qwen4 target it fails twice:

1. `DFlashModel.set_vocab` calls `Qwen4ExpTextModel.set_vocab(self)`, which uses `super()` and raises "obj must be an
   instance or subtype of type". [convert/driver.py](convert/driver.py) replays the target's own vocab path with
   explicit class calls, without editing upstream files.
2. The target's `tokenizer-compat/tokenizer_config.json` names transformers-5's `TokenizersBackend`, while the
   converter pins transformers 4.57.6. Stage a copy of the target's config and tokenizer files (no weights needed),
   with only that field changed to `PreTrainedTokenizerFast`.

```bash
docker build -t qwen4-convert convert/        # llama.cpp's converter + CPU torch; run it with --network none
docker run --rm --network none --user 1000:1000 -e HOME=/tmp --entrypoint python3 \
  -v $PWD/convert:/work:ro -v <draft>:/draft:ro -v <staged target meta>:/target:ro -v <out>:/out \
  qwen4-convert /work/driver.py /draft --target-model-dir /target --outtype bf16 --outfile /out/Qwen4-35B-A3B-DFlash2-BF16.gguf
```

The result (81 tensors, 790.5 MB) has the same tokens, types, merges, pre-tokenizer (`qwen4`) and special ids as the
ggml-org target GGUF ([convert/vocabcmp.py](convert/vocabcmp.py)), plus mask 248077, target layers
[20, 24, 28, 32, 36] and block size 8.

## What others report (day one)

- **Unsloth** ([guide](https://unsloth.ai/docs/models/qwen4)), its own numbers:
  - *Expert cache:* when the model doesn't fit, `--moe-cache-mib` is about 2x. Decode on 24 GB is 131-138 tok/s
    with the cache against 69-72 without; 16 GB 127 against 70; 8 GB 95 against 53.
  - *MTP:* 1.2-1.3x on code at n-max 1-3, greedy, thinking off. Acceptance is 0.89 at n-max 1, 0.68 at 2 and
    0.48-0.51 at 3; they recommend `--spec-draft-n-max 2`.
  - *Our runs:* 1.48x for the cache on Q8_0. MTP is 1.30x / 1.29x / 1.17x at n-max 1 / 2 / 3, accepting 0.777 /
    0.571 / 0.403 at T 1.0 with thinking on.
- **The Dark Factory** ([video](https://www.youtube.com/watch?v=hiKaZa2NZjY)): 136 blind-graded jobs (coding,
  everyday, factory, transfer, trust).
  - Scores: Qwen4 4-bit 106, 2-bit 107, 1-bit 98. Qwen3.8-27B 111, Inkling 2 Mini 113, GLM-5.3 Flash 113,
    Qwen3.6-35B-A3B 89.
  - Head to head with Qwen3.8, Qwen4 won 10 jobs to 15 (a sign test gives about p 0.42).
  - Our T76 math run has the opposite order: Qwen4 282 of 400 against the 27B's 255 and 254 (p 0.0005 paired).
    Which is stronger depends on the task.
  - Qwen4 used the fewest tokens per job (about 6,500, against 8,500 for Qwen3.8). We see the same short
    thinking.
- **SimplyExplain** ([video](https://www.youtube.com/watch?v=Tnq9WQXuPv8)): a guide compiled from the model card,
  ggml-org, Unsloth and Artificial Analysis, with no tests of its own. It recommends Unsloth's UD-IQ4_XS (about
  20.5 GB) for 24 GB cards.
- **Hugging Face** ([blog](https://huggingface.co/blog/qwen4)) on the architecture:
  - Each QSA query picks up to 512 groups of 4 tokens, so 2,048 tokens.
  - Each token carries 4 residual streams.
  - The 20.5B PLE table is read 16 rows per token at layer 2.
  - Day-0 support in transformers, llama.cpp, vLLM and SGLang.

## Predictions that failed

- MTP's acceptance at n-max 3 (0.403, predicted 0.5-0.85). At n-max 1 and 2 it's 0.777 and 0.571, both inside
  the ranges preregistered for them.
- DFlash2 at n-max 7 (1.05x and 2.43 tokens per step, predicted 1.2-2.5x and 2.5-5).
- Speculation under concurrency: predicted within ±15% of no speculation at 4 streams, measured -17% (MTP) and
  -31% (DFlash2).
- 1M long read: predicted 800-2,500 tok/s and 15-35 tok/s decode, measured 646 and 10.7 (at ub 1024).
- Q8_0 should raise DFlash2's acceptance: it didn't.

## vLLM (PR #71659) on one 24 GB card

Built from the PR head 0f18137535 with vLLM's own `docker/Dockerfile`, `torch_cuda_arch_list='8.6 8.9'`
([vllm/build-vllm-pr.sh](vllm/build-vllm-pr.sh); `nvcc_threads=1`: two builds at `nvcc_threads=2` died on
nondeterministic compiler crashes). Served by [vllm/vllm-serve.sh](vllm/vllm-serve.sh): offline (`--network none`),
uid 1000, and no remote code, using these flags:

```
--language-model-only                              # the multimodal processor otherwise wants trust_remote_code
--tokenizer /model/tokenizer-compat --tokenizer-mode hf --chat-template /model/tokenizer-compat/chat_template.jinja
--reasoning-parser qwen4                           # tokenizer_mode auto picks qwen4, which needs the remote tokenizer
--cpu-offload-gb 5                                 # see below
```

**Neither 4-bit checkpoint fits a 24 GB card in vLLM.** RadixArk's NVFP4 and Tech2wild's int4 W4A16 quantize only
the routed experts; attention, linear attention, the shared expert, router, hyper-connections, embeddings and lm_head
stay bf16. NVFP4's Marlin repack ran out of memory at 22.93 GiB allocated. `--cpu-offload-gb 5` boots, but those
weights then cross PCIe on every step:

| | single stream | 2 streams | 4 streams |
|---|---|---|---|
| vLLM NVFP4, 5 GB offloaded | 19.9 tok/s | 35.1 | 58.3 |
| vLLM W4A16 / W4A8, 5 GB offloaded | 19.9 / 20.0 | | |
| llama.cpp Q4_K_M, all on the card | 126.3 | 201.0 | 282.9 |

NVFP4 has no FP4 math on the 3090 or 4090 (that's Blackwell). vLLM runs it weight-only through Marlin, with bf16
activations. W4A8 is `--moe-backend humming` with `VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8"}'`; the boot
log's kernel table should read `HummingIndexedExperts [w=uint4, a=int8]`. A 24 GB vLLM setup needs a checkpoint
with the non-expert layers quantized too, or two cards.

## Next

- MTP under concurrency at n-max 1-2: the streams table above used n-max 3.

## Scripts

| | |
|---|---|
| `scripts/serve.sh` | starts llama-server on 127.0.0.1:18060 with a label and logs |
| `scripts/waitready.sh` | waits for /health, fails on OOM in the log |
| `scripts/specbench.py ARM [greedy]` | the 8-request single-user workload |
| `scripts/summarize.py ARM...` | medians, ratios, and acceptance from the server's own timing lines |
| `scripts/concbench.py ARM 1,2,3,4` | concurrent streams, prompts rotated, 512 tokens each |
| `scripts/editbench.py ARM [TEXT_ROOT]` | the edit workload (the answer repeats its input) |
| `scripts/buildlong.py TARGET [TEXT_ROOT]`, `longread.py` | the long needle prompt and its run |
| `convert/` | the DFlash2 converter image, driver, vocabulary check and size report |
| `vllm/build-vllm-pr.sh`, `vllm/vllm-serve.sh` | builds the vLLM PR image for sm86 + sm89; serves it offline |
| `scripts/vstream.py` | decode speed from streaming, for servers without timings (vLLM) |
| `scripts/quality_gsm8k.py`, `scripts/quality_ppl.py` | HyperQwen's GSM8K and perplexity, reimplemented |

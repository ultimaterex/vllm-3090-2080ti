# vLLM on an RTX 3090 + RTX 2080 Ti

Run **Qwen4-35B-A3B** in vLLM across one RTX 3090 (sm86) and one RTX 2080 Ti 22 GB (sm75), FP8 KV cache, up to the
model's native 1M context. Two ways to split it:

- **Pipeline parallel (PP2) + MTP**: 2.5-3.5x faster prefill and ~50% more throughput under parallel load. Best for
  agents, RAG, long prompts and several users. `mixed/launch-pp2.sh`
- **Tensor parallel (TP2) + DFlash2**: fastest single-request decode (~210 tok/s on code) and the full 1M context.
  `mixed/launch-tp2.sh`

Mixed-architecture tensor parallelism normally deadlocks: each rank picks different kernels and code paths by
GPU generation, so the ranks issue different collectives and wait on each other forever. This repo makes both
ranks take the same (Turing) code paths while each card still runs kernels compiled for its own architecture.

## Results

Qwen4-35B-A3B AutoRound INT4 (W4A16), FP8 KV, 128K max context, single request, temperature 0.
Prefill = best of 2 runs with a unique prefix (no prefix-cache hits). Decode = steady-state tok/s over a 512-token
answer (first to last token), mean of 2 runs. KV pool = tokens vLLM reports at startup.

### Tensor parallel (TP2)

| Config (TP2: 2080 Ti + 3090) | Prefill 4K | 32K | 64K | 120K | Decode code | prose | math | KV pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 K=7, batch 2048 | 2,114 | 1,803 | 1,728 | 1,632 | 204 | 87 | 221 | 992K |
| DFlash2 K=7, batch 4096 | 2,325 | 2,209 | 2,136 | 2,016 | 208 | 83 | 209 | 931K |
| **DFlash2 K=7, batch 8192 (default)** | **2,327** | **2,255** | **2,181** | **2,061** | **213** | **91** | **218** | **822K** |
| DFlash2 K=7, batch 16384 | 2,289 | 2,262 | 2,192 | 2,070 | 213 | 84 | 219 | 616K |
| MTP n=3, batch 8192 | 2,312 | 2,094 | 1,987 | 1,849 | 121 | 82 | 120 | 1,026K |
| No speculation, batch 8192 | 2,422 | 2,279 | 2,192 | 2,071 | 75 | 75 | 75 | 1,458K |

### Pipeline parallel (PP2)

The 2080 Ti runs the first layers, the 3090 the rest (`VLLM_PP_LAYER_PARTITION="<2080Ti>,<3090>"`, 40 layers).
Only the activations cross PCIe once per step, so the missing P2P barely matters, and each card runs at its own speed.
Moving layers to the 3090 speeds up prefill but shrinks the KV pool (the 3090 then holds most of the weights).

| Split (2080 Ti / 3090), batch 8192 | Prefill 4K | 32K | 64K | 120K | Decode code | prose | math | KV pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16/24, no speculation | | 4.9K | | 4.3K | 113 | 113 | 113 | 1,250K |
| 14/26, no speculation | 4,358 | 5,804 | 5,728 | 5,380 | 116 | 116 | 116 | 970K |
| **12/28, MTP n=3** | **5,404** | **5,887** | **5,906** | **5,536** | **181** | **120** | **173** | **470K** |
| 12/28, no speculation | 4,341 | 5,994 | 5,975 | 5,610 | 117 | 117 | 117 | 868K |
| 10/30, no speculation | 4,808 | 7,409 | 7,666 | 7,375 | 120 | 120 | 120 | 668K |

DFlash2 does not work with PP (the engine requires PP1 for its capture path); MTP does.

**Parallel requests** (8 slots, 512-token answers; prefill = N parallel 8K prompts):

| | 1 req | 4 req total / each | 8 req total / each | 4x8K prefill, slowest TTFT | 8x8K prefill, slowest TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP2 + DFlash2 | 209 | 213 / 84 | 322 / 65 | 2.4K tok/s, 14.5 s | 2.5K tok/s, 27.3 s |
| PP2 12/28, no speculation | 118 | 260 / 77 | **473** / 65 | 5.9K tok/s, 5.9 s | 6.6K tok/s, 10.5 s |
| PP2 12/28 + MTP, 4 slots x 256K (`launch-pp2.sh` default) | 174 | **264** / 90 | | **6.3K tok/s, 5.4 s** | |

**Quality**: perplexity over ~20K tokens is the same for PP2 FP16 on the mixed pair (5.1635) and for the same model
in BF16 on a single 3090 (5.1636). Greedy outputs diverge after a few dozen tokens, as expected from FP16 vs BF16 rounding.

### Int8 lm_head + shared expert

AutoRound W4A16 leaves `lm_head` (1 GB), the shared experts and the MTP fc layers in BF16, and decode reads all of
them on every token: `lm_head` alone was about a third of the bytes per token. `tools/quantize_dense_int8.py`
rewrites a checkpoint with those layers in int8 (group 128, RTN with a per-group MSE scale search). The image needs
`mixed/lmhead_quant_patch.py` to load a quantized `lm_head`; `mixed/Dockerfile` applies it.

PP2 12/28 + MTP n=3, uncensored variant of the same checkpoint, 262K context:

| | JSON | Tool call | Code | Prose | Math | Decode after 48K prompt | Perplexity prose / code / docs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| W4A16 as published | 234 | 217 | 197 | 147 | 195 | 204 | 1.0549 / 1.3387 / 7.2191 |
| **+ int8 lm_head, shared expert, MTP fc** | **279** | **268** | **230** | **170** | **248** | **242** | 1.0553 / 1.3377 / 7.2176 |
| + same layers in int4 instead | 274 | 259 | 216 | 169 | 229 | 237 | 1.0548 / 1.3678 / 7.3995 |

TP2 + DFlash2 K=7, 1M context (`launch-tp2.sh`), same prompts:

| | JSON | Tool call | Code | Prose | Math | Decode after 48K prompt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W4A16 as published | 215 | 193 | 181 | 113 | 184 | 96 |
| **+ int8 lm_head, shared expert, MTP fc** | **240** | **214** | **203** | **121** | **207** | **104** |

The TP2 gain is smaller (+7-12%) because TP already splits `lm_head` across both cards.
Prefill is unchanged in both modes. The MTP attention layers stay BF16: the fused QSA qkv+indexer loader
cannot mix quantized and BF16 shards.

```bash
python tools/quantize_dense_int8.py /models/Qwen4-35B-A3B-W4A16-AutoRound /models/Qwen4-35B-A3B-W4A16-AutoRound-int8dense
```

### Single card

| Single 2080 Ti, no speculation | Prefill ~9K | Decode | KV pool | Max context |
| --- | ---: | ---: | ---: | ---: |
| batch 512 | ~1.4K | 88 | 30K | 22K |

TP2 notes:

- Prefill tops out around 2.3K tok/s (2.1K at 120K). There is no P2P between these cards, so every layer's
  all-reduce goes through host shared memory, and the 2080 Ti sets the pace. Batches above 8192 don't help.
- DFlash2 is the best drafter here: 213-218 tok/s on code/math. Prose is drafted poorly (84-91 tok/s).
- Without speculation TP2 is slower than a single 2080 Ti (75 vs 88 tok/s): the split pays off through the drafter
  and the KV capacity, not raw decode.
- The first boot takes ~15 minutes while FlashInfer JIT-compiles its sm75 kernels. Later boots take ~4 minutes
  (the cache persists in `.cache/`).

1M context: with `MAX_MODEL_LEN=1048576`, `GPU_UTIL=0.98` and batch 4096 the KV pool is 1.6M tokens; a 528K-token needle
prompt is answered correctly (prefill averages ~1.5K tok/s at that length, about 6 minutes). Decode and short prefill are unchanged.
Reasoning (`qwen4`) and tool-call parsing work (`mixed/launch-tp2.sh` enables both).

Reproduce (stops other containers using the image; results go to `bench/results-*.jsonl`):

```bash
MODEL=... DRAFT=... bench/run-all.sh b-dflash-8192 b-mtp-8192 b-none-8192          # TP2
MODEL=... TP=1 PP=2 PART=12,28 bench/run-all.sh pp-mtp-8192 pp-none-8192             # PP2
CONC=1 MODEL=... TP=1 PP=2 PART=12,28 bench/run-all.sh c8-pp-none-8192               # 1/4/8 parallel
QUALITY=1 ...                                                                         # perplexity, needs bench/ppl-text.txt
```

## What changed vs. a plain sm75 build

1. **Extensions built for both architectures**: the sm75 FlashQLA (Gated DeltaNet) extension and the custom CUDA
   ops are compiled with `TORCH_CUDA_ARCH_LIST="7.5;8.6"` (`docker/sm75/Dockerfile`, `tools/flashqla_sm75_patches/sm_legacy.py`).
2. **One code path on both ranks** (`mixed/Dockerfile`, enabled by `VLLM_SM75_SPOOF=1`):
   - vLLM's platform capability (its vendored pynvml) reports sm75 on every rank. torch/Triton still see the real
     capability, so Triton compiles native kernels per card (spoofing torch makes Triton emit sm75 cubins that the
     3090 can't load).
   - The DFlash2 sm75 transport is selected through the platform capability instead of `torch.cuda`, so both ranks
     agree on it.
   - FlashInfer RMSNorm uses its CUDA kernel on all ranks (the CuTe DSL path would be compiled for the reported
     sm_75 on the 3090 and fail).
3. **Launcher**: `SKIP_KV_CONCURRENCY_CHECK` opt-out for shared-pool configs.
4. **Profiles** in `profiles/3090-2080Ti/`.

## Build

Needs Docker with the NVIDIA runtime and a driver that supports CUDA 13.0. The build pulls the official
vLLM v0.34.0 image (~20 GB) and needs about 30 GB of free disk space.

```bash
mixed/build.sh            # -> vllm-3090-2080ti:latest
```

## Run

```bash
# checkpoint: an AutoRound W4A16 Qwen4-35B-A3B, e.g. ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound
# drafter:    a Qwen4-35B-A3B DFlash2 model (architecture DFlash2DraftModel)
PORT=8000 mixed/launch-tp2.sh /models/Qwen4-35B-A3B-W4A16-AutoRound /models/Qwen4-35B-A3B-DFlash2

# pipeline split + MTP (the checkpoint's own MTP head), 4 requests x 256K sharing one KV pool
PORT=8000 PART=12,28 mixed/launch-pp2.sh /models/Qwen4-35B-A3B-W4A16-AutoRound
```

- Put the **2080 Ti first** in `GPUS` (default `1,0`): the DFlash2 route requires rank 0 to be sm75, and with PP the
  first stage also carries the embeddings.
- `SKIP_KV_CONCURRENCY_CHECK=1` (set by `launch-pp2.sh`) lets the launcher boot when `MAX_NUM_SEQS x MAX_MODEL_LEN`
  exceeds the KV pool; requests then share the pool and vLLM queues them when it is full.
- The launcher mounts only the model directory, so the checkpoint must not contain symlinks that point outside it.
- Single 2080 Ti without speculation: `launcher.sh --profile 3090-2080Ti/qwen4-35b-a3b-int4-nospec-fp8kv-1x2080ti-22k.env --gpu-devices <2080Ti> --tp-size 1`
  with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Known gaps

- The checkpoint directory must be self-contained (no symlinks out of it). With symlinked tokenizer files the container
  loads a fallback tokenizer and the `qwen4` reasoning parser fails with "failed to tokenize reasoning strings".
- TP2 prefill (~2.3K tok/s) is well below a single 3090; use PP2 (5.5-7.4K tok/s) when prefill matters.
- PP2 cannot use DFlash2, and with MTP the 12/28 split holds ~470-540K tokens, not 1M. For 1M use TP2.
- The 3090 must still run the sm75 code paths: the stock Qwen4 attention kernels need BF16, which the 2080 Ti lacks.
- Only Qwen4-35B-A3B INT4 has been tested on the mixed pair. The other profiles are from the sm75 base and assume matched Turing cards.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.

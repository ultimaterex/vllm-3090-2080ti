# vLLM on an RTX 3090 + RTX 2080 Ti

Run **Qwen4-35B-A3B** in vLLM with tensor parallelism across one RTX 3090 (sm86) and one RTX 2080 Ti 22 GB (sm75),
with DFlash2 speculative decoding, FP8 KV cache and up to the model's native 1M context.

Mixed-architecture tensor parallelism normally deadlocks: each rank picks different kernels and code paths by
GPU generation, so the ranks issue different collectives and wait on each other forever. This repo makes both
ranks take the same (Turing) code paths while each card still runs kernels compiled for its own architecture.

## Results

Qwen4-35B-A3B AutoRound INT4 (W4A16), FP8 KV, 128K max context, single request, temperature 0.
Prefill = best of 2 runs with a unique prefix (no prefix-cache hits). Decode = steady-state tok/s over a 512-token
answer (first to last token), mean of 2 runs. KV pool = tokens vLLM reports at startup.

| Config (TP2: 2080 Ti + 3090) | Prefill 4K | 32K | 64K | 120K | Decode code | prose | math | KV pool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DFlash2 K=7, batch 2048 | 2,114 | 1,803 | 1,728 | 1,632 | 204 | 87 | 221 | 992K |
| DFlash2 K=7, batch 4096 | 2,325 | 2,209 | 2,136 | 2,016 | 208 | 83 | 209 | 931K |
| **DFlash2 K=7, batch 8192 (default)** | **2,327** | **2,255** | **2,181** | **2,061** | **213** | **91** | **218** | **822K** |
| DFlash2 K=7, batch 16384 | 2,289 | 2,262 | 2,192 | 2,070 | 213 | 84 | 219 | 616K |
| MTP n=3, batch 8192 | 2,312 | 2,094 | 1,987 | 1,849 | 121 | 82 | 120 | 1,026K |
| No speculation, batch 8192 | 2,422 | 2,279 | 2,192 | 2,071 | 75 | 75 | 75 | 1,458K |

| Single 2080 Ti, no speculation | Prefill ~9K | Decode | KV pool | Max context |
| --- | ---: | ---: | ---: | ---: |
| batch 512 | ~1.4K | 88 | 30K | 22K |

Takeaways:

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

Reproduce: `MODEL=... DRAFT=... bench/run-all.sh b-dflash-8192 b-mtp-8192 b-none-8192` (stops other containers
using the image; results go to `bench/results-*.jsonl`).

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
3. **Profiles** in `profiles/3090-2080Ti/`.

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
```

- Put the **2080 Ti first** in `GPUS` (default `1,0`): the DFlash2 route requires rank 0 to be sm75.
- The launcher mounts only the model directory, so the checkpoint must not contain symlinks that point outside it.
- Single 2080 Ti without speculation: `launcher.sh --profile 3090-2080Ti/qwen4-35b-a3b-int4-nospec-fp8kv-1x2080ti-22k.env --gpu-devices <2080Ti> --tp-size 1`
  with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Known gaps

- The checkpoint directory must be self-contained (no symlinks out of it). With symlinked tokenizer files the container
  loads a fallback tokenizer and the `qwen4` reasoning parser fails with "failed to tokenize reasoning strings".
- Prefill (~2.3K tok/s) is well below a single 3090 (4-7K tok/s).
- Only Qwen4-35B-A3B INT4 has been tested on the mixed pair. The other profiles are from the sm75 base and assume matched Turing cards.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.

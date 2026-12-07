# vLLM on an RTX 3090 + RTX 2080 Ti

Run **Qwen4-35B-A3B** in vLLM with tensor parallelism across one RTX 3090 (sm86) and one RTX 2080 Ti 22 GB (sm75),
with DFlash2 speculative decoding, FP8 KV cache and 128K context.

Mixed-architecture tensor parallelism normally deadlocks: each rank picks different kernels and code paths by
GPU generation, so the ranks issue different collectives and wait on each other forever. This repo makes both
ranks take the same (Turing) code paths while each card still runs kernels compiled for its own architecture.

## Results

Qwen4-35B-A3B AutoRound INT4 (W4A16), DFlash2 K=7, FP8 KV, single request, temperature 0:

| Setup | Decode | Prefill | KV pool | Max context |
| --- | ---: | ---: | ---: | ---: |
| 2080 Ti + 3090, TP2, DFlash2 | **206 tok/s** | ~1.5-1.6k tok/s | 992K tokens | 128K (needle OK at 95K) |
| 2080 Ti alone, no speculation | 88 tok/s | ~1.4k tok/s | 30K tokens | 22K |

Decode = 512-token code answer. Prefill = 9K and 90K prompts. No P2P between the cards (NCCL shared-memory
transport), so prefill is bound by the 2080 Ti plus PCIe all-reduce. The first boot takes ~15 minutes while
FlashInfer JIT-compiles its sm75 kernels.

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

- The `qwen4` reasoning parser rejects this tokenizer here, so the scripts run with `REASONING_PARSER=none`.
- Prefill is ~3x slower than a 3090 alone. Larger `MAX_BATCHED_TOKENS` is untested.
- Only Qwen4-35B-A3B INT4 has been tested on the mixed pair. The other profiles are from the sm75 base and assume matched Turing cards.

## License

Apache-2.0. See `LICENSE` and `NOTICE`.

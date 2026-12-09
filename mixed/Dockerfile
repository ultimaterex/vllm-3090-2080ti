ARG BASE_IMAGE=vllm-3090-2080ti:base
FROM ${BASE_IMAGE}
# Mixed 2080 Ti + 3090 TP: vLLM's platform capability (vendored pynvml) reports sm75 on every rank so both
# ranks take the same code paths. torch/Triton keep the real capability so kernels compile for each card.
RUN printf '\nimport os as _os\nif _os.environ.get("VLLM_SM75_SPOOF") == "1":\n    nvmlDeviceGetCudaComputeCapability = lambda handle: (7, 5)\n' >> /usr/local/lib/python3.12/dist-packages/vllm/third_party/pynvml.py
# DFlash2 sm75 transport is chosen per rank via torch capability -> ranks diverge on mixed cards. Use the (spoofable) platform.
RUN sed -i 's/torch.cuda.get_device_capability() == (7, 5)/__import__("vllm.platforms", fromlist=["current_platform"]).current_platform.get_device_capability() == (7, 5)/' /usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/dflash2_sm75.py
# FlashInfer norm: 3090 would pick the CuTe DSL kernel (built for the spoofed sm_75 -> KeyError). Use the CUDA norm on all ranks.
RUN sed -i 's/^    return not _cute_dsl_supports_arch(\*torch.cuda.get_device_capability(device))/    if __import__("os").environ.get("VLLM_SM75_SPOOF") == "1":\n        return True\n    return not _cute_dsl_supports_arch(*torch.cuda.get_device_capability(device))/' /usr/local/lib/python3.12/dist-packages/flashinfer/norm/__init__.py
# Quantized lm_head support (int8 lm_head = ~20% faster decode, see README "Int8 lm_head + shared expert").
COPY lmhead_quant_patch.py /tmp/lmhead_quant_patch.py
RUN python3 /tmp/lmhead_quant_patch.py && rm /tmp/lmhead_quant_patch.py

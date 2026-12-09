#!/usr/bin/env python3
"""Quantize the layers an AutoRound W4A16 Qwen4-35B-A3B checkpoint leaves in BF16 but reads on every token:
lm_head, the shared experts and the MTP fc layers. Default int8 group-128 (RTN with per-group MSE scale search);
perplexity unchanged, decode ~+20% on 3090 + 2080 Ti. int4 for these costs ~2.5% perplexity.
usage: quantize_dense_int8.py SRC DST [--lm-bits 8|0] [--shared 8|4|0] [--mtp 8|4|0]
Needs a CUDA GPU, torch, safetensors, compressed-tensors. Unchanged shards are hardlinked (same filesystem) .
The image needs mixed/lmhead_quant_patch.py (built in by mixed/Dockerfile) to load a quantized lm_head."""
import argparse, json, os, re, shutil, torch
from safetensors import safe_open
from safetensors.torch import save_file
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--lm-bits", type=int, default=8)
ap.add_argument("--shared", type=int, default=8)
ap.add_argument("--mtp", type=int, default=8)
ap.add_argument("--group", type=int, default=128)
a = ap.parse_args()
G = a.group

def quant(w, bits):
    w = w.float().cuda(); o, i = w.shape
    wg = w.view(o, i // G, G); qmax = 2 ** (bits - 1) - 1
    amax = wg.abs().amax(-1, keepdim=True).clamp(min=1e-8)
    best_s, best_e = None, None
    for f in torch.linspace(0.75, 1.0, 26):
        s = amax * f / qmax
        q = (wg / s).round().clamp(-qmax - 1, qmax)
        e = ((q * s - wg) ** 2).sum(-1, keepdim=True)
        if best_e is None: best_s, best_e = s.clone(), e
        else:
            m = e < best_e; best_s = torch.where(m, s, best_s); best_e = torch.where(m, e, best_e)
    q = (wg / best_s).round().clamp(-qmax - 1, qmax).view(o, i).to(torch.int8).cpu()
    rel = (((q.cuda().float().view(o, i // G, G) * best_s) - wg).norm() / wg.norm()).item()
    return pack_to_int32(q, bits), best_s.squeeze(-1).half().cpu(), rel

def target(k):
    if not k.endswith(".weight"): return 0
    n = k[:-7]
    if n == "lm_head": return a.lm_bits
    if n.startswith("mtp."):
        if re.search(r"\.shared_expert\.(gate|up|down)_proj$", n) or n in ("mtp.fc_embedding", "mtp.fc_hidden"):
            return a.mtp
        return 0
    if re.search(r"\.shared_expert\.(gate|up|down)_proj$", n): return a.shared
    return 0

os.makedirs(a.dst, exist_ok=True)
idx = json.load(open(f"{a.src}/model.safetensors.index.json"))
wm = idx["weight_map"]; changed = {}
files = sorted(set(wm.values()))
for f in files:
    keys = [k for k, v in wm.items() if v == f]
    if not any(target(k) for k in keys):
        os.link(f"{a.src}/{f}", f"{a.dst}/{f}"); continue
    out = {}
    with safe_open(f"{a.src}/{f}", "pt") as s:
        for k in s.keys():
            t = s.get_tensor(k); b = target(k)
            if not b: out[k] = t; continue
            n = k[:-7]; p, sc, rel = quant(t, b)
            out[n + ".weight_packed"] = p; out[n + ".weight_scale"] = sc
            out[n + ".weight_shape"] = torch.tensor(list(t.shape), dtype=torch.int64)
            changed[n] = b
            if n == "lm_head" or "layers.0." in n: print(f"{n} int{b} rel_err {rel:.4f}", flush=True)
    save_file(out, f"{a.dst}/{f}", metadata={"format": "pt"})
    for k in keys:
        if target(k): del wm[k]
    for n in [n for n in changed if wm.get(n + ".weight") is None and n + ".weight_packed" not in wm]:
        for suf in (".weight_packed", ".weight_scale", ".weight_shape"): wm[n + suf] = f
json.dump(idx, open(f"{a.dst}/model.safetensors.index.json", "w"), indent=2)

for f in os.listdir(a.src):
    if f.endswith(".safetensors") or f == "model.safetensors.index.json" or os.path.exists(f"{a.dst}/{f}"): continue
    if f == "config.json": continue
    p = f"{a.src}/{f}"
    (shutil.copytree if os.path.isdir(p) else shutil.copy2)(p, f"{a.dst}/{f}")

c = json.load(open(f"{a.src}/config.json")); qc = c["quantization_config"]
ig = qc["ignore"]
new_ig = [x for x in ig if x not in changed and not x.startswith("re:^mtp")]
if a.mtp:  # replace mtp regex with explicit leftovers (anything mtp.* non-expert we did not quantize)
    for k in wm:
        if k.startswith("mtp.") and ".experts." not in k and k.endswith(".weight"):
            n = k[:-7]
            if n not in changed and n not in new_ig and not n.endswith(("norm", "layernorm")): new_ig.append(n)
else:
    new_ig += [x for x in ig if x.startswith("re:^mtp")]
new_ig = [x for x in new_ig if not (x.startswith("mtp.") and "self_attn" in x)]
new_ig.append("re:^mtp\\..*\\.self_attn\\..*")  # fused QSA qkv+indexer loader cannot mix quantized and BF16 shards
qc["ignore"] = new_ig
if "lm_head" in changed:
    qc["config_groups"]["group_lm"] = {"targets": ["re:.*lm_head$"], "weights": {"num_bits": a.lm_bits, "type": "int",
        "symmetric": True, "group_size": G, "strategy": "group", "dynamic": False},
        "input_activations": None, "output_activations": None, "format": "pack-quantized"}
for b in sorted(set(v for n, v in changed.items() if n != "lm_head")):
    if b == 4: continue  # matches the checkpoint's existing int4 "Linear" group
    qc["config_groups"][f"group_dense{b}"] = {"targets": [r"re:.*shared_expert\.(gate|up|down)_proj$", r"re:^mtp\.fc_(embedding|hidden)$"],
        "weights": {"num_bits": b, "type": "int", "symmetric": True, "group_size": G, "strategy": "group", "dynamic": False},
        "input_activations": None, "output_activations": None, "format": "pack-quantized"}
json.dump(c, open(f"{a.dst}/config.json", "w"), indent=2)
print("quantized", len(changed), "tensors;", {b: sum(1 for v in changed.values() if v == b) for b in set(changed.values())})

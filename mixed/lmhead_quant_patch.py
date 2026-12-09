# Pass quant_config to the Qwen4 ParallelLMHead (main model + MTP) so a quantized lm_head (compressed-tensors) loads.
# No effect on checkpoints that leave lm_head unquantized.
import sys,re,os,vllm
d=os.path.join(os.path.dirname(vllm.__file__),"models/qwen4_exp/nvidia")
for f in ("model.py","mtp.py"):
    p=os.path.join(d,f);s=open(p).read()
    s2=re.sub(r'(ParallelLMHead\(\n\s+config\.vocab_size,\n\s+config\.hidden_size,\n)(\s+)prefix=maybe_prefix\(prefix, "lm_head"\),',
              lambda m: m.group(1)+m.group(2)+'quant_config=self.quant_config,\n'+m.group(2)+'prefix=maybe_prefix(prefix, "lm_head"),', s)
    assert s2!=s, p; open(p,'w').write(s2); print("patched",p)

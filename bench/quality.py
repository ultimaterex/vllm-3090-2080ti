#!/usr/bin/env python3
"""quality.py BASE_URL TAG -> perplexity over a fixed text (prompt_logprobs) + greedy outputs saved to bench/greedy-TAG.json"""
import json, math, sys, urllib.request, pathlib
BASE, TAG = sys.argv[1], sys.argv[2]
MODEL = sys.argv[3] if len(sys.argv) > 3 else json.load(urllib.request.urlopen(BASE + "/v1/models"))["data"][0]["id"]
def post(path, body):
    r = urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))
text = pathlib.Path(__file__).with_name("ppl-text.txt").read_text()
chunks = [text[i:i + 12000] for i in range(0, len(text), 12000)]
nll = n = 0
for c in chunks:
    j = post("/v1/completions", {"model": MODEL, "prompt": c, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})
    for d in j["choices"][0]["prompt_logprobs"][1:]:
        if d: lp = max(v["logprob"] for v in d.values()) if len(d) == 1 else list(d.values())[0]["logprob"]; nll -= lp; n += 1
PROMPTS = ["Write a Python function that parses ISO-8601 durations, with tests.",
           "Explain how a refrigerator works to a 10-year-old.",
           "Write a haiku sequence about autumn rain, five haiku.",
           "List the steps to set up a WireGuard VPN on Ubuntu, with commands.",
           "Prove that the square root of 2 is irrational."]
outs = []
for p in PROMPTS:
    j = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 256,
                                      "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    outs.append(j["choices"][0]["message"]["content"])
pathlib.Path(__file__).with_name(f"greedy-{TAG}.json").write_text(json.dumps(outs, indent=1))
print(json.dumps({"tag": TAG, "ppl": round(math.exp(nll / n), 4), "tokens": n}), flush=True)

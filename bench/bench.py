#!/usr/bin/env python3
"""Benchmark a running OpenAI-compatible vLLM server: prefill sweep, pure decode, spec acceptance."""
import json, re, sys, time, urllib.request
PORT, TAG = sys.argv[1], sys.argv[2]
BASE = f"http://127.0.0.1:{PORT}"
MODEL = json.load(urllib.request.urlopen(BASE + "/v1/models"))["data"][0]["id"]
FILL = "The archive room smelled of old paper and dust, and the clerk sorted ledgers by year. "  # ~18 tok

def metrics():
    t = urllib.request.urlopen(BASE + "/metrics").read().decode()
    g = lambda n: sum(float(x) for x in re.findall(rf"^{n}(?:{{[^}}]*}})? ([0-9.e+]+)$", t, re.M))
    return g("vllm:spec_decode_num_draft_tokens_total"), g("vllm:spec_decode_num_accepted_tokens_total")

def stream(content, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = last = None; usage = None
    with urllib.request.urlopen(r, timeout=3600) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            j = json.loads(line[5:])
            if j.get("usage"): usage = j["usage"]
            if j.get("choices") and (j["choices"][0].get("delta") or {}).get("content"):
                now = time.time(); first = first or now; last = now
    return t0, first, last, usage

out = {"tag": TAG}
stream("hi", 4)  # warm
for k in (4, 16, 32, 64, 120):
    vals = []
    for rep in range(2):
        t0, first, _, u = stream(f"[{time.time()}] " + FILL * int(k * 1000 / 18) + "\nSummarize in one word.", 1)
        vals.append(u["prompt_tokens"] / (first - t0))
    out[f"pp{k}k"] = round(max(vals))
PROMPTS = {"code": "Write a Python module implementing an LRU cache class with get/put, type hints, docstrings and unit tests.",
           "prose": "Write a long, detailed short story about a lighthouse keeper who discovers a message in a bottle.",
           "math": "Solve step by step: a train leaves at 3pm at 80 km/h, another at 4pm at 110 km/h on the same track. When and where does the second catch up? Then generalize the formula and verify it with three more examples."}
d0 = metrics()
for name, p in PROMPTS.items():
    vals = []
    for rep in range(2):
        _, first, last, u = stream(f"[{time.time()}] " + p, 512)
        vals.append((u["completion_tokens"] - 1) / (last - first))
    out[f"tg_{name}"] = round(sum(vals) / 2, 1)
d1 = metrics()
draft, acc = d1[0] - d0[0], d1[1] - d0[1]
out["accept"] = f"{acc/draft:.0%}" if draft else "-"
print(json.dumps(out), flush=True)

#!/usr/bin/env python3
"""conc.py PORT TAG -> aggregate decode tok/s at 1/4/8 concurrent requests + concurrent 8k prefill."""
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
PORT, TAG = sys.argv[1], sys.argv[2]
BASE = f"http://127.0.0.1:{PORT}"
MODEL = json.load(urllib.request.urlopen(BASE + "/v1/models"))["data"][0]["id"]
PROMPTS = ["Write a Python module implementing an LRU cache class with get/put, type hints, docstrings and unit tests.",
           "Write a long, detailed short story about a lighthouse keeper who finds a message in a bottle.",
           "Explain step by step how TCP congestion control works, with examples.",
           "Write a Rust command-line tool that counts word frequencies in files, with tests.",
           "Solve step by step: a train leaves at 3pm at 80 km/h, another at 4pm at 110 km/h. When does the second catch up? Generalize.",
           "Write a detailed travel guide for three days in Kyoto.",
           "Implement Dijkstra's algorithm in TypeScript with a binary heap and explain the complexity.",
           "Write a SQL schema for a library system and ten example queries with explanations."]
FILL = "The archive room smelled of old paper and dust, and the clerk sorted ledgers by year. "
def req(content, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; usage = None
    with urllib.request.urlopen(r, timeout=3600) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            j = json.loads(line[5:])
            if j.get("usage"): usage = j["usage"]
            if first is None and j.get("choices") and (j["choices"][0].get("delta") or {}).get("content"): first = time.time()
    return t0, first, time.time(), usage
out = {"tag": TAG}
req("hi", 4)
for n in (1, 4, 8):
    with ThreadPoolExecutor(n) as ex:
        t = time.time(); rs = list(ex.map(lambda i: req(f"[{time.time()}:{i}] " + PROMPTS[i % 8], 512), range(n))); wall = time.time() - t
    toks = sum(r[3]["completion_tokens"] for r in rs)
    out[f"tg_x{n}_total"] = round(toks / wall, 1)
    out[f"tg_x{n}_per_req"] = round(sum(r[3]["completion_tokens"] / (r[2] - r[1]) for r in rs) / n, 1)
for n in (4, 8):
    with ThreadPoolExecutor(n) as ex:
        t = time.time(); rs = list(ex.map(lambda i: req(f"[{time.time()}:{i}] " + FILL * 450 + "\nSummarize in one word.", 1), range(n))); wall = time.time() - t
    out[f"pp8k_x{n}_total"] = round(sum(r[3]["prompt_tokens"] for r in rs) / wall)
    out[f"pp8k_x{n}_ttft_max_s"] = round(max(r[1] - r[0] for r in rs if r[1]) if any(r[1] for r in rs) else wall, 1)
print(json.dumps(out), flush=True)

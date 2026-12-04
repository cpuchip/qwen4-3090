#!/usr/bin/env python3
"""H66 spec workload: 4 prompts x 2 seeds, README thinking sampling (T 1.0, top_p 0.95, top_k 20), max_tokens 1024.
Writes one JSON line per request: decode tok/s, tokens, draft counts. Usage: specbench.py ARM_LABEL"""
import json, sys, time, urllib.request
arm = sys.argv[1]
GREEDY = len(sys.argv) > 2 and sys.argv[2] == "greedy"
P = {"code": "Write a Python function that merges two sorted singly linked lists into one sorted list. Include a short docstring and a usage example.",
     "math": "A tank holds 1,200 litres. Pipe A fills it in 30 minutes and pipe B empties it in 45 minutes. Both start with the tank one quarter full. How long until it is full? Show your steps.",
     "prose": "Write a short story of about 300 words about a lighthouse keeper who finds a message in a bottle.",
     "explain": "Explain how a hash map handles collisions, comparing separate chaining and open addressing, with their trade-offs."}
with open(f"spec-{arm}.jsonl", "w") as f:
    for seed in (11, 12):
        for k, p in P.items():
            body = {"messages": [{"role": "user", "content": p}], "temperature": 1.0, "top_p": 0.95, "top_k": 20,
                    "max_tokens": 1024, "seed": seed}
            if GREEDY: body.update({"temperature": 0.0, "top_k": 1, "top_p": 1.0})
            t0 = time.time()
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18060/v1/chat/completions",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
            tm = r.get("timings", {})
            rec = {"arm": arm, "prompt": k, "seed": seed, "n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"),
                   "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"), "finish": r["choices"][0]["finish_reason"],
                   "wall": round(time.time() - t0, 2), "content_head": (r["choices"][0]["message"].get("content") or "")[:80]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(json.dumps(rec, ensure_ascii=False)); sys.stdout.flush()

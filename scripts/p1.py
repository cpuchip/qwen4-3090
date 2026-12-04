#!/usr/bin/env python3
"""H66 P1: three fixed prompts, README thinking-mode sampling, one fixed seed each. Prints the answer and timings."""
import json, sys, time, urllib.request
P = ["What is the capital of France? Answer in one word.",
     "What is 17 x 23? Give just the number.",
     "Write a Python function reverse_string(s) that returns s reversed. Keep it under 5 lines; code only."]
out = []
for i, p in enumerate(P):
    body = {"messages": [{"role": "user", "content": p}], "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "max_tokens": 6000, "seed": 1000 + i, "timings_per_token": False}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18060/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
    m = r["choices"][0]["message"]; tm = r.get("timings", {})
    rec = {"prompt": p, "content": m.get("content"), "reasoning_chars": len(m.get("reasoning_content") or ""),
           "finish": r["choices"][0]["finish_reason"], "usage": r.get("usage"),
           "decode_tps": tm.get("predicted_per_second"), "prompt_tps": tm.get("prompt_per_second"), "wall_s": round(time.time() - t0, 1)}
    out.append(rec); print(json.dumps(rec, ensure_ascii=False)); sys.stdout.flush()
    json.dump({"raw": r}, open(f"p1-{i}.json", "w"), ensure_ascii=False)

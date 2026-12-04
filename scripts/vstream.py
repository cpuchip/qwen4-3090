#!/usr/bin/env python3
"""Decode speed for servers that return no timings (vLLM): streaming chat completions, decode tok/s measured from the
first streamed token to the last ((completion_tokens - 1) / that time), completion_tokens from the final usage chunk.
Same prompts and sampling as specbench.py / concbench.py (thinking on, T 1.0, top_p 0.95, top_k 20).

  python3 vstream.py single TAG              4 prompts x seeds 11, 12, max_tokens 1024, one at a time
  python3 vstream.py conc TAG 1,2,3,4        4 rounds per C, prompts rotated, 512 tokens each with ignore_eos
Env API (default http://127.0.0.1:18060/v1). Writes vstream-TAG.jsonl."""
import json, os, statistics, sys, threading, time, urllib.request
API = os.environ.get("API", "http://127.0.0.1:18060/v1")
P = ["Write a Python function that merges two sorted singly linked lists into one sorted list. Include a short docstring and a usage example.",
     "A tank holds 1,200 litres. Pipe A fills it in 30 minutes and pipe B empties it in 45 minutes. Both start with the tank one quarter full. How long until it is full? Show your steps.",
     "Write a short story of about 300 words about a lighthouse keeper who finds a message in a bottle.",
     "Explain how a hash map handles collisions, comparing separate chaining and open addressing, with their trade-offs."]
NAMES = ["code", "math", "prose", "explain"]


def stream(prompt, seed, max_tokens, ignore_eos=False):
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "top_p": 0.95,
            "top_k": 20, "seed": seed, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(API + "/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = t_last = None; usage = None; finish = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.time(); t_first = t_first or now; t_last = now
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    n = (usage or {}).get("completion_tokens") or 0
    dec = (n - 1) / (t_last - t_first) if t_first and t_last and t_last > t_first and n > 1 else None
    return {"n": n, "tps": dec, "ttft": round(t_first - t0, 3) if t_first else None, "wall": round(time.time() - t0, 3), "finish": finish}


mode, tag = sys.argv[1], sys.argv[2]
with open(f"vstream-{tag}.jsonl", "a") as f:
    if mode == "single":
        for seed in (11, 12):
            for name, p in zip(NAMES, P):
                rec = {"tag": tag, "prompt": name, "seed": seed, **stream(p, seed, 1024)}
                f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec), flush=True)
        rows = [json.loads(l) for l in open(f"vstream-{tag}.jsonl") if json.loads(l).get("prompt")]
        print(f"{tag} single median {statistics.median(r['tps'] for r in rows if r['tps']):.1f} tok/s", flush=True)
    else:
        for C in [int(x) for x in sys.argv[3].split(",")]:
            aggs, per = [], []
            for rnd in range(4):
                out = [None] * C
                def one(i):
                    out[i] = stream(P[(i + rnd) % 4], 100 * C + 10 * rnd + i, 512, ignore_eos=True)
                th = [threading.Thread(target=one, args=(i,)) for i in range(C)]
                t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
                tot = sum(o["n"] for o in out); aggs.append(tot / wall); per += [o["tps"] for o in out if o["tps"]]
                f.write(json.dumps({"tag": tag, "C": C, "round": rnd, "wall": round(wall, 3), "tokens": tot, "agg": round(tot / wall, 2), "streams": out}) + "\n"); f.flush()
            print(f"{tag} C={C}: aggregate median {statistics.median(aggs):.1f} tok/s (rounds {', '.join(f'{x:.0f}' for x in aggs)}), "
                  f"per-stream median {statistics.median(per):.1f}", flush=True)

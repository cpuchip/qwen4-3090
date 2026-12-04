#!/usr/bin/env python3
"""H66 P8: concurrent decode. For C in the list, 4 rounds; in round r stream i gets prompt (i + r) % 4, seed 100*C + 10*r + i.
Each request: README thinking sampling (T 1.0, top_p 0.95, top_k 20), max_tokens 512, ignore_eos (exactly 512 tokens).
Aggregate = total generated tokens / round wall time. Usage: concbench.py ARM C1,C2,..."""
import json, statistics, sys, threading, time, urllib.request
arm, Cs = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
P = ["Write a Python function that merges two sorted singly linked lists into one sorted list. Include a short docstring and a usage example.",
     "A tank holds 1,200 litres. Pipe A fills it in 30 minutes and pipe B empties it in 45 minutes. Both start with the tank one quarter full. How long until it is full? Show your steps.",
     "Write a short story of about 300 words about a lighthouse keeper who finds a message in a bottle.",
     "Explain how a hash map handles collisions, comparing separate chaining and open addressing, with their trade-offs."]
def one(i, prompt, seed, out):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 1.0, "top_p": 0.95, "top_k": 20,
            "max_tokens": 512, "seed": seed, "ignore_eos": True}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18060/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
    tm = r.get("timings", {})
    out[i] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted")}
with open(f"conc-{arm}.jsonl", "a") as f:
    for C in Cs:
        aggs, per = [], []
        for r in range(4):
            out = [None] * C
            th = [threading.Thread(target=one, args=(i, P[(i + r) % 4], 100 * C + 10 * r + i, out)) for i in range(C)]
            t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
            tot = sum(o["n"] for o in out); aggs.append(tot / wall); per += [o["tps"] for o in out]
            f.write(json.dumps({"arm": arm, "C": C, "round": r, "wall": round(wall, 3), "tokens": tot, "agg": round(tot / wall, 2), "streams": out}) + "\n"); f.flush()
        print(f"{arm} C={C}: aggregate median {statistics.median(aggs):.1f} tok/s (rounds {', '.join(f'{a:.0f}' for a in aggs)}), "
              f"per-stream median {statistics.median(per):.1f}", flush=True)

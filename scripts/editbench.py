#!/usr/bin/env python3
"""H66 exploratory X4: an edit workload where the answer repeats its input (HyperQwen's LOOKUP case).
2 files from llama.cpp-fork at its checked-out commit x 2 seeds; README thinking sampling; max_tokens 3000.
Usage: editbench.py ARM"""
import json, pathlib, sys, time, urllib.request
arm = sys.argv[1]
ROOT = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "./llama.cpp")  # we used llama.cpp at 4e514e33c
FILES = ["conversion/gpt_oss.py", "scripts/sync_vendor.py"]
with open(f"edit-{arm}.jsonl", "w") as f:
    for seed in (21, 22):
        for fn in FILES:
            src = (ROOT / fn).read_text()
            p = f"Here is a Python file:\n\n```python\n{src}```\n\nReturn the complete file with a one-line comment added above every function definition saying what it does. Change nothing else. Output only the full file in one code block."
            body = {"messages": [{"role": "user", "content": p}], "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 3000, "seed": seed}
            t0 = time.time()
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18060/v1/chat/completions",
                data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
            tm = r.get("timings", {})
            rec = {"arm": arm, "file": fn, "seed": seed, "n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"),
                   "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"), "finish": r["choices"][0]["finish_reason"],
                   "load": open("/proc/loadavg").read().split()[0]}
            f.write(json.dumps(rec) + "\n"); f.flush(); print(json.dumps(rec), flush=True)

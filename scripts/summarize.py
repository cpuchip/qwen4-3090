#!/usr/bin/env python3
"""Summarize spec arms: median decode tok/s and ratio to A0, per-prompt medians, pooled acceptance, pooled tokens per
verify step (from the server's own print_timing lines: steps = accepted / (mean_len - 1)). Usage: summarize.py ARM..."""
import json, re, statistics, sys
def rows(arm): return [json.loads(l) for l in open(f"spec-{arm}.jsonl")]
base = statistics.median(r["tps"] for r in rows("a0"))
print(f"A0 median {base:.1f} tok/s")
for arm in sys.argv[1:]:
    rs = rows(arm); med = statistics.median(r["tps"] for r in rs)
    per = {}
    for r in rs: per.setdefault(r["prompt"], []).append(r["tps"])
    line = f"{arm:<22} median {med:6.1f} tok/s  x{med/base:.3f}  per prompt: " + ", ".join(f"{k} {statistics.mean(v):.0f}" for k, v in per.items())
    try:
        log = open(f"server-{arm}.log").read()
        st = [(int(a), int(g), float(m)) for a, g, m in re.findall(r"draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)", log)][-len(rs):]
        acc = sum(a for a, _, _ in st); gen = sum(g for _, g, _ in st)
        if not gen: raise FileNotFoundError
        steps = sum(a / (m - 1) for a, _, m in st if m > 1)
        ntok = sum(r["n"] for r in rs)
        line += f" | accepted/drafted {acc}/{gen} = {acc/gen:.3f}, tokens/step pooled {ntok/steps:.2f} (per request {', '.join(f'{m:.2f}' for _,_,m in st)})"
    except FileNotFoundError:
        pass
    print(line)

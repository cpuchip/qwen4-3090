#!/usr/bin/env python3
"""Sum tensor bytes in a GGUF by kind: routed experts (ffn_*_exps) per layer, the lazy PLE table, everything else."""
import sys, collections, re
sys.path.insert(0, "/opt/llama/gguf-py")
from gguf import GGUFReader
r = GGUFReader(sys.argv[1], "r")
exp = collections.Counter(); other = 0; ple = 0
for t in r.tensors:
    n = int(t.n_bytes)
    if "per_layer_token_embd" in t.name: ple += n
    elif re.search(r"\.ffn_(gate|up|down|gate_up)_exps\.", t.name): exp[int(t.name.split(".")[1])] += n
    else: other += n
G = 2**30
print(f"experts total {sum(exp.values())/G:.2f} GiB over {len(exp)} layers; per layer min {min(exp.values())/G:.3f} max {max(exp.values())/G:.3f} GiB")
print(f"non-expert (excluding the PLE table) {other/G:.2f} GiB; PLE table (lazy) {ple/G:.2f} GiB")

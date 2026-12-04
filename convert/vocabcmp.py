#!/usr/bin/env python3
"""Compare tokenizer.ggml.* between two GGUFs (hashes of arrays, scalars as is), and print the draft's dflash keys."""
import hashlib, sys
sys.path.insert(0, "/opt/llama/gguf-py")
from gguf import GGUFReader
def kv(path):
    r = GGUFReader(path, "r"); out = {}
    for name, f in r.fields.items():
        if not (name.startswith("tokenizer.ggml.") or "dflash" in name or name.startswith("general.architecture") or "target" in name or "mask" in name or "block" in name):
            continue
        try:
            v = f.contents()
        except Exception as e:
            v = f"<{e}>"
        if isinstance(v, list) and len(v) > 16:
            v = f"list[{len(v)}] sha256={hashlib.sha256(repr(v).encode()).hexdigest()[:16]}"
        out[name] = v
    return out
a, b = kv(sys.argv[1]), kv(sys.argv[2])
print("== tokenizer keys")
for k in sorted(set(a) | set(b)):
    if k.startswith("tokenizer.ggml."):
        va, vb = a.get(k, "<absent>"), b.get(k, "<absent>")
        print(("SAME " if va == vb else "DIFF ") + k, "|", va if va == vb else f"draft={va} target={vb}")
print("== draft-only keys")
for k in sorted(b):
    if not k.startswith("tokenizer.ggml."): print("  ", k, "=", b[k])

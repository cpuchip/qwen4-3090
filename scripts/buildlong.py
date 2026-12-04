#!/usr/bin/env python3
"""H66 P7b: build a long prompt from llama.cpp-fork text files (sorted paths, fixed order) up to TARGET tokens counted by the
server's /tokenize, with a needle sentence at about 10% depth. Writes long-prompt.txt and long-meta.json."""
import json, pathlib, sys, urllib.request
TARGET = int(sys.argv[1])
ROOT = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "./llama.cpp")  # any large text tree; we used llama.cpp at 4e514e33c
NEEDLE = "\n\nIMPORTANT NOTE FOR THE READER: The H66 vault code is 7319-ALPHA-4826. Remember it.\n\n"
QUESTION = "\n\n---\nQuestion: Somewhere in the material above is a sentence giving the H66 vault code. What is the H66 vault code? Reply with the code only."
def ntok(text):
    req = urllib.request.Request("http://127.0.0.1:18060/tokenize", data=json.dumps({"content": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    return len(json.load(urllib.request.urlopen(req, timeout=600))["tokens"])
files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p.suffix in (".md", ".cpp", ".h", ".c", ".py", ".cu", ".txt")
               and ".git" not in p.parts and p.stat().st_size < 400_000)
parts, used, chars = [], [], 0
for p in files:
    try: t = p.read_text(encoding="utf-8")
    except Exception: continue
    parts.append(f"\n\n===== FILE: {p.relative_to(ROOT)} =====\n{t}"); used.append(str(p.relative_to(ROOT))); chars += len(t)
    if chars > TARGET * 3.6: break
body = "".join(parts)
n = ntok(body)
while n > TARGET - 2000:   # trim from the end until under target
    body = body[: int(len(body) * (TARGET - 2000) / n)]
    n = ntok(body)
cut = int(len(body) * 0.10); cut = body.rfind("\n", 0, cut) + 1
text = body[:cut] + NEEDLE + body[cut:] + QUESTION
total = ntok(text)
needle_tok = ntok(body[:cut])
open("long-prompt.txt", "w").write(text)
meta = {"target": TARGET, "prompt_tokens": total, "needle_at_token": needle_tok, "needle_depth": round(needle_tok / total, 4),
        "files_used": len(used), "first_file": used[0], "last_file": used[-1], "chars": len(text)}
json.dump(meta, open("long-meta.json", "w"), indent=1); print(json.dumps(meta))

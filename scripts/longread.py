#!/usr/bin/env python3
"""H66 P7b: send long-prompt.txt as one user message (non-thinking sampling per the README), record the answer and timings."""
import json, time, urllib.request
text = open("long-prompt.txt").read()
body = {"messages": [{"role": "user", "content": text}], "temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
        "max_tokens": 2048, "seed": 66}
t0 = time.time(); print(time.strftime("%FT%TZ", time.gmtime()), "sent", flush=True)
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18060/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=7200))
m = r["choices"][0]["message"]; tm = r.get("timings", {})
out = {"ended": time.strftime("%FT%TZ", time.gmtime()), "wall_s": round(time.time() - t0, 1), "content": m.get("content"),
       "reasoning_chars": len(m.get("reasoning_content") or ""), "reasoning_tail": (m.get("reasoning_content") or "")[-300:],
       "finish": r["choices"][0]["finish_reason"], "usage": r.get("usage"), "timings": tm}
json.dump(out, open("longread-result.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, ensure_ascii=False)[:1500])

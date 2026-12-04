#!/usr/bin/env python3
"""Perplexity the way HyperQwen's bench/quality_battery.py measures it (github.com/syv-ai/HyperQwen), against a vLLM
server (it needs /v1/completions with prompt_logprobs): 40 windows of 1,200 characters each of
  en:   wikitext-2-raw-v1 test, the concatenated text, windows at 0, 1200, 2400, ...
  da:   fineweb-2 dan_Latn test, documents shuffled with random.Random(0), the first 40 longer than 1,500 characters,
        each cut to its first 1,200 characters
  code: Python source, up to 4 windows per file (>800 characters each) from the sorted files of CODE_DIR
Each window is scored on its own (no context across windows); PPL = exp(-sum logprob / tokens) per language and overall.
HyperQwen's code windows came from vLLM 0.28's v1/core; ours come from whatever CODE_DIR holds, so only en and da
compare across reports.

  python3 quality_ppl.py TAG WIKITEXT2_TEST.json FINEWEB2_DAN_TEST.jsonl CODE_DIR [--api http://127.0.0.1:18060/v1]"""
import argparse, glob, json, math, os, random, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("wikitext"); ap.add_argument("fineweb"); ap.add_argument("code_dir")
ap.add_argument("--api", default="http://127.0.0.1:18060/v1"); ap.add_argument("--model", default="qwen4")
a = ap.parse_args()

items = []
txt = json.load(open(a.wikitext, encoding="utf-8"))["text"]
for i in range(0, min(len(txt), 40 * 1200), 1200):
    items.append(("en", txt[i:i + 1200]))
tb = [json.loads(l)["text"] for l in open(a.fineweb, encoding="utf-8")]
random.Random(0).shuffle(tb)
n = 0
for d in tb:
    if len(d) > 1500:
        items.append(("da", d[:1200])); n += 1
    if n >= 40:
        break
for f in sorted(glob.glob(os.path.join(a.code_dir, "*.py"))):
    s = open(f, encoding="utf-8").read()
    for i in range(0, min(len(s), 4 * 1200), 1200):
        if len(s[i:i + 1200]) > 800:
            items.append(("code", s[i:i + 1200]))
    if sum(1 for l, _ in items if l == "code") >= 40:
        break


def one(item):
    lang, text = item
    body = {"model": a.model, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0, "echo": False}
    req = urllib.request.Request(a.api + "/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1200))
    lps = []
    for e in r["choices"][0]["prompt_logprobs"][1:]:
        if e is None:
            continue
        v = list(e.values())[0]
        lps.append(v["logprob"] if isinstance(v, dict) else v)
    return lang, sum(lps), len(lps)


t0 = time.time()
with ThreadPoolExecutor(2) as ex:
    res = list(ex.map(one, items))
agg = {}
for lang, s, k in res:
    x = agg.setdefault(lang, [0.0, 0]); x[0] += s; x[1] += k
out = {lang: {"ppl": round(math.exp(-s / k), 4), "tokens": k} for lang, (s, k) in agg.items()}
ts, tn = sum(s for s, _ in agg.values()), sum(k for _, k in agg.values())
out["all"] = {"ppl": round(math.exp(-ts / tn), 4), "tokens": tn}
json.dump({"tag": a.tag, "ppl": out, "windows": len(items)}, open(f"ppl-{a.tag}.json", "w"), indent=1)
print(a.tag, "PPL", out, f"{time.time() - t0:.0f}s")

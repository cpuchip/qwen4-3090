#!/usr/bin/env python3
"""GSM8K the way HyperQwen's bench/quality_battery.py measures it (github.com/syv-ai/HyperQwen), against any
OpenAI-compatible server: the first N questions of the GSM8K test split, the question followed by
"Solve step by step, then give the final answer as 'Final answer: <number>'.", greedy (temperature 0), thinking off
(chat_template_kwargs enable_thinking false), max_tokens 768, and the same answer extraction ("Final answer:" first,
else the last number in the reply).

  python3 quality_gsm8k.py TAG GSM8K_TEST.jsonl [--n 200] [--api http://127.0.0.1:18060/v1] [--par 4]

GSM8K_TEST.jsonl has one {"question", "answer"} per line (openai/gsm8k, main/test). Writes gsm8k-TAG.jsonl (one line per
question) and prints the accuracy."""
import argparse, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("data")
ap.add_argument("--n", type=int, default=200); ap.add_argument("--api", default="http://127.0.0.1:18060/v1")
ap.add_argument("--par", type=int, default=4); ap.add_argument("--model", default="qwen4")
a = ap.parse_args()
SUFFIX = "\n\nSolve step by step, then give the final answer as 'Final answer: <number>'."
rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][:a.n]


def extract_num(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    return m[-1].replace(",", "") if m else None


def one(i_row):
    i, row = i_row
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    body = {"model": a.model, "messages": [{"role": "user", "content": row["question"] + SUFFIX}], "max_tokens": 768,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(a.api + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1200))
    txt = r["choices"][0]["message"].get("content") or ""
    m = re.search(r"Final answer:\s*\**\s*\$?(-?[\d,]*\.?\d+)", txt)
    pred = m.group(1).replace(",", "") if m else extract_num(txt)
    try:
        ok = abs(float(pred) - float(gold)) < 1e-6
    except Exception:
        ok = False
    return {"i": i, "gold": gold, "pred": pred, "ok": ok, "tokens": r["usage"]["completion_tokens"],
            "finish": r["choices"][0]["finish_reason"], "reply": txt}


t0 = time.time()
with ThreadPoolExecutor(a.par) as ex:
    res = list(ex.map(one, enumerate(rows)))
with open(f"gsm8k-{a.tag}.jsonl", "w", encoding="utf-8") as f:
    for r in res:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
acc = sum(r["ok"] for r in res) / len(res)
print(f"{a.tag} GSM8K n={len(res)} acc={acc:.3f} ({sum(r['ok'] for r in res)}/{len(res)}) "
      f"mean_tokens={sum(r['tokens'] for r in res) / len(res):.0f} length_stops={sum(r['finish'] == 'length' for r in res)} "
      f"{time.time() - t0:.0f}s")

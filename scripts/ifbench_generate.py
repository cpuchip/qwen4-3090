#!/usr/bin/env python3
"""Generate IFBench responses (github.com/allenai/IFBench, data/IFBench_test.jsonl, 300 prompts; wc -l says 299, as the last line has no newline) from any
OpenAI-compatible server, in the format IFBench's run_eval.py reads: one {"prompt", "response"} per line, the response
being the answer text only (thinking excluded). Thinking stays at the chat template's default; sampling is the model
card's thinking-mode setting (T 1.0, top_p 0.95, top_k 20) with seed = the line number; max_tokens 16384. This follows
how HyperQwen ran IFBench (model-default thinking and sampling, official eval scripts).

  python3 ifbench_generate.py TAG IFBench_test.jsonl [--api http://127.0.0.1:18060/v1] [--par 4] [--max-tokens 16384]
                              [--effort xhigh|high|low] [--first N]

--effort passes chat_template_kwargs {reasoning_effort} (Qwen4's template: xhigh, high, low, off; its default is high).
--first N runs only the first N prompts (a paired subset).

Writes ifbench-TAG.responses.jsonl (for run_eval) and ifbench-TAG.meta.jsonl (tokens, finish, thinking length).
Resumes: prompts already in the meta file are skipped. Then grade offline:
  python -m run_eval --input_data=IFBench_test.jsonl --input_response_data=ifbench-TAG.responses.jsonl --output_dir=eval-TAG"""
import argparse, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("data")
ap.add_argument("--api", default="http://127.0.0.1:18060/v1"); ap.add_argument("--par", type=int, default=4)
ap.add_argument("--max-tokens", type=int, default=16384); ap.add_argument("--model", default="qwen4")
ap.add_argument("--effort", default=None); ap.add_argument("--first", type=int, default=None)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
meta_p, resp_p = f"ifbench-{a.tag}.meta.jsonl", f"ifbench-{a.tag}.responses.jsonl"
done = {json.loads(l)["i"] for l in open(meta_p, encoding="utf-8")} if os.path.exists(meta_p) else set()
lock = threading.Lock()


def one(i):
    p = rows[i]["prompt"]
    body = {"model": a.model, "messages": [{"role": "user", "content": p}], "temperature": 1.0, "top_p": 0.95,
            "top_k": 20, "seed": i, "max_tokens": a.max_tokens}
    if a.effort:
        body["chat_template_kwargs"] = {"reasoning_effort": a.effort}
    t0 = time.time()
    req = urllib.request.Request(a.api + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=7200))
        m = r["choices"][0]["message"]
        resp, meta = m.get("content") or "", {"i": i, "key": rows[i].get("key"), "finish": r["choices"][0]["finish_reason"],
                                              "tokens": r["usage"]["completion_tokens"],
                                              "thinking_chars": len(m.get("reasoning_content") or ""),
                                              "secs": round(time.time() - t0, 1)}
    except Exception as e:  # recorded, the prompt then counts as failed in the eval (empty response)
        resp, meta = "", {"i": i, "key": rows[i].get("key"), "error": f"{type(e).__name__}: {str(e)[:200]}"}
    with lock:
        with open(resp_p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": p, "response": resp}, ensure_ascii=False) + "\n")
        with open(meta_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(meta) + "\n")
    print(json.dumps(meta), flush=True)


todo = [i for i in range(len(rows) if a.first is None else min(a.first, len(rows))) if i not in done]
print(f"{a.tag}: {len(todo)} to run of {len(rows)}", flush=True)
with ThreadPoolExecutor(a.par) as ex:
    list(ex.map(one, todo))

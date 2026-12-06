#!/usr/bin/env python3
"""Head-to-head apples-to-apples HTTP benchmark: ferrite-qwen4 vs SGLang combo_b6 baseline."""
import concurrent.futures
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:30000/v1/chat/completions"
MODEL = "qwen4"

SGLANG_BASE = {
    "coding_off": 82.0,
    "coding_low": 70.6,
    "prose_off": 52.0,
    "long_qsa": 32.9,
    "batch_c4": 177.1,
    "batch_c8": 283.6,
}

def call(prompt, effort="off", max_tokens=256, temp=0.0):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    u = data.get("usage", {})
    return dt, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), data["choices"][0]["message"]

def main():
    import os
    oracle_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sglang_oracle.json")
    oracle = {c["name"]: c for c in json.load(open(oracle_path))}
    coding_p = oracle["coding_256"]["prompt"]
    prose_p = oracle["prose_256"]["prompt"]
    qsa_p = oracle["long_qsa"]["prompt"]

    # Warmup (compile/capture CUDA graphs for c=1, c=4, c=8)
    print("Warming up CUDA graphs...")
    call("What is 2+2?", effort="off", max_tokens=8, temp=0.0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda i: call(f"Count to 5 (run {i}).", effort="off", max_tokens=8), range(4)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda i: call(f"Count to 5 (run {i}).", effort="off", max_tokens=8), range(8)))

    print("\n=== SINGLE-STREAM BENCHMARKS ===")
    results = {}
    for key, prompt, effort, max_tok in [
        ("coding_off", coding_p, "off", 256),
        ("coding_low", coding_p, "low", 256),
        ("prose_off", prose_p, "off", 256),
        ("long_qsa", qsa_p, "low", 64),
    ]:
        dt, pt, ct, _ = call(prompt, effort=effort, max_tokens=max_tok, temp=0.0)
        tps = ct / dt
        base = SGLANG_BASE[key]
        results[key] = tps
        print(f"  {key:<12}: {ct:3d} tok / {dt:5.2f}s = {tps:6.1f} tok/s  (SGLang: {base:5.1f} -> {tps/base:.2f}x) [prompt={pt}]")

    # Sampled (OMP temp=0.6) check!
    dt, pt, ct, _ = call(coding_p, effort="low", max_tokens=256, temp=0.6)
    print(f"  {'coding_t06':<12}: {ct:3d} tok / {dt:5.2f}s = {ct/dt:6.1f} tok/s  (OMP temp=0.6 rejection sampling!)")

    print("\n=== BATCH BENCHMARKS (unique prompts so no prefix shortcut) ===")
    for key, c in [("batch_c4", 4), ("batch_c8", 8)]:
        prompts = [f"Task #{i}: " + coding_p for i in range(c)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(lambda p: call(p, effort="off", max_tokens=256, temp=0.0), prompts))
        wall = time.perf_counter() - t0
        tot_ct = sum(o[2] for o in outs)
        agg = tot_ct / wall
        base = SGLANG_BASE[key]
        results[key] = agg
        print(f"  {key:<12}: {tot_ct:4d} tok / {wall:5.2f}s = {agg:6.1f} agg tok/s ({agg/c:5.1f}/req)  (SGLang: {base:5.1f} -> {agg/base:.2f}x)")

if __name__ == "__main__":
    main()

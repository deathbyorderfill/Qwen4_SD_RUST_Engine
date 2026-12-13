#!/usr/bin/env python3
"""Head-to-head benchmark: Ferrite-Qwen4 v6 vs SGLang using Qwen4 recommended sampling params:
  temperature=1.0, top_p=0.95, top_k=20, reasoning_effort="high", max_tokens=16384
Measures TTFT, decode tok/s, end-to-end tok/s, thinking/content length, and CONC=4 aggregate tok/s.
"""
import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request

SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "reasoning_effort": "high",
    "max_tokens": 16384,
}

SINGLE_PROMPTS = [
    (
        "math_aime",
        "How many ordered triples (a, b, c) of positive integers satisfy "
        "lcm(a, b) = 1000, lcm(b, c) = 2000, and lcm(c, a) = 2000? "
        "Show your full derivation and end with the final integer answer.",
    ),
    (
        "coding_lsm",
        "Implement a complete, self-contained in-memory LSM-tree key-value store in Python "
        "supporting put(key, val), get(key), delete(key) with tombstones, range_scan(start, end), "
        "WAL replay, SSTable flushing when memtable exceeds threshold, per-SSTable bloom filters, "
        "and leveled compaction. Include a brief complexity analysis and unit tests.",
    ),
    (
        "debug_concurrency",
        "Find every concurrency bug, deadlock, memory ordering issue, and edge case in the "
        "following pseudocode for a bounded multi-producer multi-consumer ring buffer, explain "
        "exact interleavings that trigger each failure, and provide a corrected C++20 implementation:\n\n"
        "```cpp\n"
        "template<typename T, size_t N>\n"
        "class Ring {\n"
        "  T buf[N];\n"
        "  std::atomic<size_t> head{0}, tail{0};\n"
        "public:\n"
        "  bool push(T x) {\n"
        "    size_t t = tail.load(std::memory_order_relaxed);\n"
        "    if ((t + 1) % N == head.load(std::memory_order_relaxed)) return false;\n"
        "    buf[t] = std::move(x);\n"
        "    tail.store((t + 1) % N, std::memory_order_relaxed);\n"
        "    return true;\n"
        "  }\n"
        "  bool pop(T& out) {\n"
        "    size_t h = head.load(std::memory_order_relaxed);\n"
        "    if (h == tail.load(std::memory_order_relaxed)) return false;\n"
        "    out = std::move(buf[h]);\n"
        "    head.store((h + 1) % N, std::memory_order_relaxed);\n"
        "    return true;\n"
        "  }\n"
        "};\n"
        "```",
    ),
    (
        "prose_consensus",
        "Compare Raft, Multi-Paxos, and EPaxos for a geo-distributed transactional key-value store "
        "spanning 5 continents. Analyze normal-case commit latency, leader failover behavior, "
        "read leases vs quorum reads, joint consensus membership changes, and failure modes under "
        "asymmetric network partitions.",
    ),
]

BATCH_C4_PROMPTS = [
    (
        "c4_math",
        "Prove that there are infinitely many primes congruent to 3 modulo 4, and then find the "
        "smallest positive integer n > 1 such that n^4 + 4 is prime or prove none exists.",
    ),
    (
        "c4_code_rust",
        "Write a clean, safe Rust implementation of a generic LRU cache with O(1) get and put "
        "using arena-indexed nodes (no unsafe code), plus unit tests covering eviction and updates.",
    ),
    (
        "c4_systems",
        "Explain how Linux io_uring eliminates syscall overhead compared to epoll, detailing "
        "submission/completion ring memory barriers, registered buffers, SQPOLL mode, and "
        "backpressure handling.",
    ),
    (
        "c4_algo",
        "Design an O(n log n) algorithm to compute the area of the union of n axis-aligned "
        "rectangles in 2D using coordinate compression and a segment tree. Provide complete "
        "Python code and prove the time and space complexity.",
    ),
]


def stream_request(url: str, model: str, prompt: str, extra_body: dict, timeout: int = 600):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": SAMPLING["temperature"],
        "top_p": SAMPLING["top_p"],
        "top_k": SAMPLING["top_k"],
        "reasoning_effort": SAMPLING["reasoning_effort"],
        "max_tokens": SAMPLING["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body.update(extra_body)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    reasoning_chars = 0
    content_chars = 0
    content_tail = []
    usage = {}
    finish_reason = None
    n_chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                ct = delta.get("content") or ""
                if rc or ct:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_chunks += 1
                    reasoning_chars += len(rc)
                    content_chars += len(ct)
                    if ct:
                        content_tail.append(ct)
                        if len(content_tail) > 80:
                            content_tail = content_tail[-40:]
    wall = time.perf_counter() - t0
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    if ttft is None:
        ttft = wall
    dec_s = max(wall - ttft, 1e-6)
    e2e_tps = ct / wall if wall > 0 else 0.0
    dec_tps = (max(ct - 1, 0)) / dec_s if ct > 1 else e2e_tps
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "wall_s": round(wall, 3),
        "ttft_s": round(ttft, 3),
        "decode_s": round(dec_s, 3),
        "e2e_tps": round(e2e_tps, 2),
        "decode_tps": round(dec_tps, 2),
        "reasoning_chars": reasoning_chars,
        "content_chars": content_chars,
        "finish_reason": finish_reason,
        "tail": "".join(content_tail)[-240:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000/v1/chat/completions")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--send-chat-template-kwargs", action="store_true")
    args = ap.parse_args()

    extra = {}
    if args.send_chat_template_kwargs:
        extra["chat_template_kwargs"] = {"reasoning_effort": SAMPLING["reasoning_effort"]}

    # Warmup (short single + c=4)
    print(f"[{args.label}] Warming up...", flush=True)
    w = stream_request(
        args.url,
        args.model,
        "What is 17 * 23? Answer briefly.",
        {**extra, "max_tokens": 128},
    )
    print(
        f"  warmup: pt={w['prompt_tokens']} ct={w['completion_tokens']} "
        f"rchars={w['reasoning_chars']} cchars={w['content_chars']} "
        f"ttft={w['ttft_s']}s e2e={w['e2e_tps']} tok/s",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(
                stream_request,
                args.url,
                args.model,
                f"Compute {10+i} * {20+i}.",
                {**extra, "max_tokens": 64},
            )
            for i in range(4)
        ]
        for f in futs:
            f.result()

    results = {
        "label": args.label,
        "sampling": SAMPLING,
        "single": {},
        "batch_c4": {},
    }

    print(f"\n[{args.label}] === SINGLE-STREAM (temp=1.0, top_p=0.95, top_k=20, high, max=16384) ===", flush=True)
    tot_ct = 0
    tot_wall = 0.0
    tot_dec = 0.0
    for name, prompt in SINGLE_PROMPTS:
        r = stream_request(args.url, args.model, prompt, extra)
        results["single"][name] = r
        tot_ct += r["completion_tokens"]
        tot_wall += r["wall_s"]
        tot_dec += r["decode_s"]
        print(
            f"  {name:<18}: {r['completion_tokens']:5d} tok | wall={r['wall_s']:6.2f}s "
            f"ttft={r['ttft_s']:5.2f}s | dec={r['decode_tps']:6.1f} e2e={r['e2e_tps']:6.1f} tok/s "
            f"| think={r['reasoning_chars']:5d}ch ans={r['content_chars']:5d}ch fin={r['finish_reason']}",
            flush=True,
        )

    results["single_summary"] = {
        "total_completion_tokens": tot_ct,
        "total_wall_s": round(tot_wall, 3),
        "weighted_decode_tps": round(tot_ct / max(tot_dec, 1e-6), 2),
        "weighted_e2e_tps": round(tot_ct / max(tot_wall, 1e-6), 2),
        "mean_decode_tps": round(
            sum(r["decode_tps"] for r in results["single"].values()) / len(SINGLE_PROMPTS), 2
        ),
        "mean_e2e_tps": round(
            sum(r["e2e_tps"] for r in results["single"].values()) / len(SINGLE_PROMPTS), 2
        ),
        "mean_ttft_s": round(
            sum(r["ttft_s"] for r in results["single"].values()) / len(SINGLE_PROMPTS), 3
        ),
    }
    ss = results["single_summary"]
    print(
        f"  SINGLE SUMMARY    : {ss['total_completion_tokens']} tok / {ss['total_wall_s']:.2f}s | "
        f"weighted dec={ss['weighted_decode_tps']:.1f} e2e={ss['weighted_e2e_tps']:.1f} tok/s | "
        f"mean ttft={ss['mean_ttft_s']:.2f}s",
        flush=True,
    )

    print(f"\n[{args.label}] === CONC=4 BATCH (temp=1.0, top_p=0.95, top_k=20, high, max=16384) ===", flush=True)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            name: ex.submit(stream_request, args.url, args.model, prompt, extra)
            for name, prompt in BATCH_C4_PROMPTS
        }
        c4_runs = {name: f.result() for name, f in futs.items()}
    c4_wall = time.perf_counter() - t0
    c4_tot_ct = sum(r["completion_tokens"] for r in c4_runs.values())
    c4_agg = c4_tot_ct / c4_wall
    c4_mean_req_tps = sum(r["e2e_tps"] for r in c4_runs.values()) / len(c4_runs)
    results["batch_c4"] = {
        "wall_s": round(c4_wall, 3),
        "total_completion_tokens": c4_tot_ct,
        "agg_tps": round(c4_agg, 2),
        "mean_per_req_e2e_tps": round(c4_mean_req_tps, 2),
        "runs": c4_runs,
    }
    for name, r in c4_runs.items():
        print(
            f"  {name:<18}: {r['completion_tokens']:5d} tok | wall={r['wall_s']:6.2f}s "
            f"ttft={r['ttft_s']:5.2f}s | dec={r['decode_tps']:6.1f} e2e={r['e2e_tps']:6.1f} tok/s "
            f"| think={r['reasoning_chars']:5d}ch ans={r['content_chars']:5d}ch fin={r['finish_reason']}",
            flush=True,
        )
    print(
        f"  CONC=4 SUMMARY    : {c4_tot_ct} tok / {c4_wall:.2f}s = {c4_agg:.1f} agg tok/s "
        f"(mean {c4_mean_req_tps:.1f} tok/s/req)",
        flush=True,
    )

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

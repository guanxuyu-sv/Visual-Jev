"""The serving-matrix table (paper appendix) from matrix_hf.py / matrix_vllm.py outputs.

Latency: group completion p50/p95 and mean, amortized ms per question, and
questions per second for one stream of groups.  p95 over 2 x 60 groups is a
coarse tail; no claim about sustained-load tails is made from it.

KV: vLLM preallocates its pool, so nvidia-smi says nothing about what a group
actually holds.  Every path is therefore given the same *logical* count from
its real token counts, at 144 KiB per token for Qwen3-VL-4B in bf16
(2 x 36 layers x 8 KV heads x 128 x 2 bytes):

    S0  sum_i (P + s_i)                            nothing shared
    S1  P + N*P + sum_i s_i                        base prefix plus N fork copies,
                                                   all alive during the suffix pass
    S2  sum_i ceil((P + s_i) / B) * B              block-rounded, nothing shared
    S3  floor(P/B)*B + sum_i ceil((P mod B + s_i)/B)*B
                                                   full prefix blocks once; the
                                                   partial last block is per request

`capacity` is how many such groups fit in a fixed 8 GiB KV budget.  HF peak
allocation is reported as measured, beside the logical count.

Agreement: candidate distributions at N=32 against S0 (TV distance, argmax
flips), the execution-path drift studied in the paper's Sec. 6.

    python vdm/bench/matrix_report.py --hf hf.json --s2 s2.json --s3 s3.json --out matrix.json
"""
from __future__ import annotations

import argparse, json, math

KV_BYTES_PER_TOKEN = 2 * 36 * 8 * 128 * 2
BUDGET = 8 * 2**30


def stats(ts, n):
    s = sorted(ts)
    mean = sum(s) / len(s)
    return {"p50_ms": 1000 * s[len(s) // 2], "p95_ms": 1000 * s[int(0.95 * (len(s) - 1))],
            "mean_ms": 1000 * mean, "ms_per_q": 1000 * mean / n, "q_per_s": n / mean, "n_groups": len(s)}


def softmax(z):
    m = max(z); e = [math.exp(x - m) for x in z]; t = sum(e)
    return [x / t for x in e]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--s3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hf, s2, s3 = (json.load(open(f)) for f in (a.hf, a.s2, a.s3))
    B = s3.get("cache_config", {}).get("block_size", 16)

    rows = []
    for r in hf["runs"]:
        kv = []
        for t in r["tokens"]:
            P, ss = t["prefix"], t["suffix"]
            kv.append(sum(P + s for s in ss) if r["path"] == "S0" else P + len(ss) * P + sum(ss))
        rows.append({"path": r["path"], "mode": "cold", "N": r["N"], **stats(r["times_s"], r["N"]),
                     "peak_alloc_gib": r["peak_alloc_gib"], "peak_over_weights_gib": r["peak_over_weights_gib"],
                     "logical_kv_mib": KV_BYTES_PER_TOKEN * sum(kv) / len(kv) / 2**20,
                     "capacity_groups_8gib": int(BUDGET // (KV_BYTES_PER_TOKEN * max(kv)))})
    # prefix length on the vLLM side is the HF prefix (same text, same processor)
    P_by_N = {r["N"]: [t["prefix"] for t in r["tokens"]] for r in hf["runs"] if r["path"] == "S0"}
    for src in (s2, s3):
        for r in src["runs"]:
            kv = []
            for P, lens in zip(P_by_N[r["N"]], r["prompt_tokens"]):
                if r["path"] == "S2":
                    kv.append(sum(math.ceil((L + 1) / B) * B for L in lens))
                else:
                    full = (P // B) * B
                    kv.append(full + sum(math.ceil((L + 1 - full) / B) * B for L in lens))
            rows.append({"path": r["path"], "mode": r["mode"], "N": r["N"], **stats(r["times_s"], r["N"]),
                         "prefix_hit_rate": r.get("prefix_hit_rate"),
                         "cached_token_frac": r.get("cached_token_frac"),
                         "logical_kv_mib": KV_BYTES_PER_TOKEN * sum(kv) / len(kv) / 2**20,
                         "capacity_groups_8gib": int(BUDGET // (KV_BYTES_PER_TOKEN * max(kv)))})

    ref = hf["logits"]["S0"]
    agree = {}
    for name, d in (("S1", hf["logits"].get("S1", {})), ("S2", s2["logits"].get("S2", {})),
                    ("S3", s3["logits"].get("S3", {}))):
        ids = [i for i in d if i in ref]
        tv = sorted(0.5 * sum(abs(x - y) for x, y in zip(softmax(d[i]), softmax(ref[i]))) for i in ids)
        flips = sum(max(range(len(d[i])), key=d[i].__getitem__) != max(range(len(ref[i])), key=ref[i].__getitem__)
                    for i in ids)
        agree[name] = {"n": len(ids), "flips_vs_S0": flips, "tv_p50": tv[len(tv) // 2],
                       "tv_p95": tv[int(0.95 * (len(tv) - 1))], "tv_max": tv[-1]}

    res = {"kv_bytes_per_token": KV_BYTES_PER_TOKEN, "block_size": B, "budget_gib": 8,
           "vllm_cache_config": s3.get("cache_config"), "rows": rows, "agreement_n32": agree,
           "gpu": hf.get("gpu"), "torch": hf.get("torch"), "vllm": s3.get("vllm")}
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"{'path':<4}{'mode':<6}{'N':>4}{'p50':>9}{'p95':>9}{'ms/q':>8}{'q/s':>8}{'KV MiB':>9}{'cap':>6}  extra")
    for r in sorted(rows, key=lambda r: (r["N"], r["path"], r["mode"])):
        extra = (f"peak {r['peak_alloc_gib']:.2f} GiB" if "peak_alloc_gib" in r
                 else f"cached {r['cached_token_frac']:.3f}" if r.get("cached_token_frac") is not None else "")
        print(f"{r['path']:<4}{r['mode']:<6}{r['N']:>4}{r['p50_ms']:>9.1f}{r['p95_ms']:>9.1f}{r['ms_per_q']:>8.2f}"
              f"{r['q_per_s']:>8.1f}{r['logical_kv_mib']:>9.1f}{r['capacity_groups_8gib']:>6}  {extra}")
    print("\nagreement with S0 at N=32:", json.dumps(agree, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

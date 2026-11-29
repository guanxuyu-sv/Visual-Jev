"""Serving matrix (paper Sec. 7), vLLM side: paths S2 and S3.

    S2  independent requests, submitted together    prefix caching off
    S3  the same requests                           prefix caching on

Same images, questions, prompt text and readout as matrix_hf.py (see there for
the timing boundary).  Modes:

    cold  prefix and multimodal caches reset before every group, so the
          image's encode and prefill are inside the timed interval
    warm  (S3 only) a prefix-only request for the image runs first, untimed;
          the timed batch then finds the image prefix already in the cache.
          Reported separately; it hides the prefix cost by construction.

Prefix-cache queries and hits are read from vLLM's own counters around each
timed group, so "the shared prefix was reused" is measured, not assumed.

    python -m vdm.bench.matrix_vllm --model $VDM_ROOT/models/merged/a2_s0 \
        --items $VDM_ROOT/work/gqa_sweep/gqa_items.jsonl --prefix_caching 1 --out s3.json
"""
from __future__ import annotations

import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.bench.groups import load_groups, questions
from vdm.models.prompts import CLAIM_OPTIONS, option_token_strings, prefix_text, suffix_text


def counters(llm) -> dict[str, float]:
    out = {}
    try:
        for mt in llm.get_metrics():
            if mt.name in ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits"):
                out[mt.name] = out.get(mt.name, 0.0) + float(getattr(mt, "value", 0.0))
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix_caching", type=int, required=True)
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.5)
    ap.add_argument("--save_logits_n", type=int, default=32)
    a = ap.parse_args()

    import vllm
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=a.gpu_memory_utilization,
              enable_prefix_caching=bool(a.prefix_caching), limit_mm_per_prompt={"image": 1},
              mm_processor_cache_gb=0, logprobs_mode="processed_logits", seed=0, disable_log_stats=False)
    tok = llm.get_tokenizer()
    opt_ids = [tok(s, add_special_tokens=False)["input_ids"][0] for s in option_token_strings(16)]

    cache = {}
    try:
        cc = llm.llm_engine.vllm_config.cache_config
        cache = {"block_size": cc.block_size, "num_gpu_blocks": cc.num_gpu_blocks,
                 "gpu_memory_utilization": cc.gpu_memory_utilization}
    except Exception as e:
        cache = {"unavailable": repr(e)}

    def reqs(img, qs):
        out = []
        for q in qs:
            opts = CLAIM_OPTIONS if q["qtype"] == "claim" else q["candidates"]
            out.append(({"prompt": prefix_text("") + suffix_text(q["instruction"], opts, q["qtype"]),
                         "multi_modal_data": {"image": img}},
                        SamplingParams(max_tokens=1, temperature=1.0, seed=0, logprobs=len(opts),
                                       allowed_token_ids=opt_ids[: len(opts)]), len(opts)))
        return out

    def reset():
        llm.reset_prefix_cache()
        try:
            llm.reset_mm_cache()
        except Exception:
            pass

    groups = load_groups(a.items, "val", max(a.ns))
    imgs = []
    for path, its in groups:
        with Image.open(path) as im:
            imgs.append((path, im.convert("RGB"), its))
    modes = ["cold", "warm"] if a.prefix_caching else ["cold"]
    name = "S3" if a.prefix_caching else "S2"
    res = {"vllm": vllm.__version__, "model": a.model, "prefix_caching": bool(a.prefix_caching),
           "cache_config": cache, "image_budget": "processor default", "n_images": len(imgs),
           "passes": a.passes, "warmup_groups": a.warmup, "runs": [], "logits": {}}

    for N in a.ns:
        for mode in modes:
            def one(img, its, keep=False):
                rs = reqs(img, questions(its, N))
                reset()
                if mode == "warm":
                    llm.generate([{"prompt": prefix_text(""), "multi_modal_data": {"image": img}}],
                                 [SamplingParams(max_tokens=1, temperature=0.0)], use_tqdm=False)
                c0 = counters(llm)
                t0 = time.perf_counter()
                outs = llm.generate([r[0] for r in rs], [r[1] for r in rs], use_tqdm=False)
                vals = [[o.outputs[0].logprobs[0][opt_ids[i]].logprob for i in range(k)]
                        for o, (_, _, k) in zip(outs, rs)]
                dt = time.perf_counter() - t0
                c1 = counters(llm)
                return dt, outs, vals, {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}

            for _, img, its in imgs[: a.warmup]:
                one(img, its)
            times, toks, hits, cached = [], [], [], []
            for p in range(a.passes):
                for path, img, its in imgs:
                    dt, outs, vals, dc = one(img, its)
                    times.append(dt)
                    hits.append(dc)
                    cached.append(sum(getattr(o, "num_cached_tokens", 0) or 0 for o in outs))
                    if p == 0:
                        toks.append([len(o.prompt_token_ids) for o in outs])
                    if p == 0 and N == a.save_logits_n and mode == "cold":
                        for q, v in zip(questions(its, N), vals):
                            res["logits"].setdefault(name, {})[q["item_id"]] = v
            q = sum(h.get("vllm:prefix_cache_queries", 0) for h in hits)
            h = sum(h.get("vllm:prefix_cache_hits", 0) for h in hits)
            rec = {"path": name, "mode": mode, "N": N, "times_s": times, "prompt_tokens": toks,
                   "prefix_cache_queries": q, "prefix_cache_hits": h,
                   "prefix_hit_rate": (h / q) if q else None,
                   # per request, from RequestOutput: prompt tokens served from the prefix cache
                   "cached_tokens_per_group": cached,
                   "cached_token_frac": sum(cached) / max(1, a.passes * sum(map(sum, toks)))}
            res["runs"].append(rec)
            s = sorted(times)
            hr = f"{rec['cached_token_frac']:.3f}"
            print(f"N={N:<3} {name} {mode:<5} p50 {1000*s[len(s)//2]:7.1f} ms  p95 {1000*s[int(0.95*(len(s)-1))]:7.1f} ms"
                  f"  {1000*sum(s)/len(s)/N:6.2f} ms/q  hit {hr}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

"""The same decision workload served by vLLM, for comparison with sweep.py.

Every request is the exact prompt text Visual Jev builds (shared prefix + one
question suffix ending at "Answer:"), and the readout is the same quantity: one
decoding step restricted to the option-letter tokens, whose processed logprobs
are the softmax over the supplied options only.

Modes, all timed as synchronized wall time per image group after warm-up:
  batch         all N requests of one image submitted together
  primed_batch  a prefix-only request first (so its full KV blocks are cached),
                then the N requests; only meaningful with prefix caching on
  serial        the N requests one after another

Prefix and multimodal caches are reset before every timed group, so no image
benefits from an earlier one -- the same condition the HF paths run under.

    python vllm_baseline.py --items gqa_items.jsonl --model Qwen3-VL-4B-Instruct \
        --prefix_caching 1 --out vllm_apc.json
"""
from __future__ import annotations

import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.bench.groups import load_groups, questions
from vdm.models.prompts import CLAIM_OPTIONS, option_token_strings, prefix_text, suffix_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix_caching", type=int, default=1)
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--modes", nargs="+", default=["batch", "primed_batch", "serial"])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.45)
    ap.add_argument("--max_pixels", type=int, default=0, help="0 = the processor default, as in the paper's sweep")
    ap.add_argument("--probs_n", type=int, default=8, help="save per-question probabilities at this N for parity")
    args = ap.parse_args()

    import vllm
    from PIL import Image
    from vllm import LLM, SamplingParams

    mm_kwargs = {"max_pixels": args.max_pixels} if args.max_pixels else None
    llm = LLM(model=args.model, max_model_len=4096, gpu_memory_utilization=args.gpu_memory_utilization,
              enable_prefix_caching=bool(args.prefix_caching), limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs=mm_kwargs, mm_processor_cache_gb=0, logprobs_mode="processed_logprobs", seed=0)
    tok = llm.get_tokenizer()
    opt_ids = []
    for s in option_token_strings(16):
        t = tok(s, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, s
        opt_ids.append(t[0])

    def request(img, q):
        opts = CLAIM_OPTIONS if q["qtype"] == "claim" else q["candidates"]
        text = prefix_text("") + suffix_text(q["instruction"], opts, q["qtype"])
        sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=len(opts), allowed_token_ids=opt_ids[: len(opts)])
        return {"prompt": text, "multi_modal_data": {"image": img}}, sp, len(opts)

    def run(img, qs, mode):
        reqs = [request(img, q) for q in qs]
        if mode == "batch":
            return llm.generate([r[0] for r in reqs], [r[1] for r in reqs], use_tqdm=False), reqs
        if mode == "primed_batch":
            llm.generate([{"prompt": prefix_text(""), "multi_modal_data": {"image": img}}],
                         [SamplingParams(max_tokens=1, temperature=0.0)], use_tqdm=False)
            return llm.generate([r[0] for r in reqs], [r[1] for r in reqs], use_tqdm=False), reqs
        outs = []
        for r in reqs:
            outs += llm.generate([r[0]], [r[1]], use_tqdm=False)
        return outs, reqs

    def reset():
        llm.reset_prefix_cache()
        try:
            llm.reset_mm_cache()
        except Exception:
            pass

    groups = load_groups(args.items, "val", max(args.ns))
    res = {"vllm": vllm.__version__, "model": args.model, "prefix_caching": bool(args.prefix_caching),
           "max_pixels": args.max_pixels or "processor default", "repeats": args.repeats, "warmup": args.warmup,
           "sweep": [], "probs": {}}
    for N in args.ns:
        usable = groups[: args.repeats + args.warmup]
        for mode in args.modes:
            if mode == "primed_batch" and not args.prefix_caching:
                continue
            times, prompt_tokens = [], []
            for r, (path, its) in enumerate(usable):
                with Image.open(path) as im:
                    img = im.convert("RGB")
                qs = questions(its, N)
                reset()
                t0 = time.perf_counter()
                outs, reqs = run(img, qs, mode)
                dt = time.perf_counter() - t0
                if r < args.warmup:
                    continue
                times.append(dt)
                prompt_tokens.append(len(outs[0].prompt_token_ids))
                if N == args.probs_n and mode == "batch":
                    for q, o, (_, _, k) in zip(qs, outs, reqs):
                        lp = o.outputs[0].logprobs[0]
                        vals = [lp[t].logprob if t in lp else float("-inf") for t in opt_ids[:k]]
                        res["probs"][q["item_id"]] = vals
            rec = {"N": N, "path": f"vllm_{mode}", "times_s": times,
                   "total_s_mean": sum(times) / len(times), "per_question_ms": 1000 * sum(times) / len(times) / N,
                   "prompt_tokens_mean": sum(prompt_tokens) / len(prompt_tokens)}
            res["sweep"].append(rec)
            print(f"N={N:<3} {rec['path']:20s} {rec['total_s_mean']*1000:8.1f} ms ({rec['per_question_ms']:6.1f} ms/q) tokens~{rec['prompt_tokens_mean']:.0f}", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""Numerical parity check (paper appendix): the same questions through vLLM and through HF.

Every request is the exact text predict.py builds (shared prefix + one question
suffix ending at "Answer:").  The readout is one step restricted to the option
letters with logprobs_mode="processed_logits", so the values returned are the
candidate logits themselves, not a top-k that may or may not contain every
option.  The candidate distribution is then formed here, the same softmax the
HF path applies to its `lm_option_logits`.

Whether "processed" logits are the raw ones under the allowed-token mask is
part of what this script checks: if a temperature or penalty were applied, the
logit values would not line up with HF's even where the argmax does.

Items are the calibration portion of each benchmark (the test portion stays
untouched), whole images at a time so every question of an image is in one
submission.  All requests go to vLLM in one generate call; batch composition
and cache state are stage-8 questions and are not varied here.

    python -m vdm.bench.vllm_parity --model $VDM_ROOT/models/merged/a2_s0 \
        --hf_preds $VDM_ROOT/preds/a2_s0 --prefix_caching 0 --out parity_a2_s0.json
"""
from __future__ import annotations

import argparse, collections, hashlib, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.models.prompts import CLAIM_OPTIONS, option_token_strings, prefix_text, suffix_text

# stem -> (items file, split filter); the same files the HF predictions were made from
BENCH_ITEMS = {
    "gqa_val":    ("work/gqa_k/gqa_items.jsonl", "val"),
    "snli_ve":    ("work/other/snli_ve_test.jsonl", None),
    "textvqa_k8": ("work/other_k8/textvqa_taskood.jsonl", None),
    "tallyqa":    ("work/tallyqa/tallyqa.jsonl", None),
}


def in_calib(parent: str, frac: float = 0.3, salt: str = "vdm-calib") -> bool:
    """report.calib_mask for one id, without importing numpy-heavy modules."""
    return int(hashlib.sha1((salt + str(parent)).encode()).hexdigest()[:8], 16) % 1000 < frac * 1000


def softmax(z):
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def quantiles(xs, qs=(0.5, 0.95, 0.99, 1.0)):
    if not xs:
        return {}
    s = sorted(xs)
    return {f"p{int(q*100)}": s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))] for q in qs}


def select(stem, hf, n_target, seed):
    """Whole calibration images, shuffled, until n_target questions."""
    path, split = BENCH_ITEMS[stem]
    by_img = collections.defaultdict(list)
    for line in open(paths.under(*path.split("/"))):
        it = json.loads(line)
        if split and it.get("meta", {}).get("split") != split:
            continue
        if it["intervention"] != "none" or it["item_id"] not in hf or not in_calib(it["parent_image_id"]):
            continue
        by_img[(it["image_path"], it["shared_context"])].append(it)
    keys = sorted(by_img)
    random.Random(seed).shuffle(keys)
    out = []
    for k in keys:
        if len(out) >= n_target:
            break
        out.append((k, by_img[k]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hf_preds", required=True, help="preds dir of the same weights through HF")
    ap.add_argument("--out", required=True)
    ap.add_argument("--benches", nargs="+", default=list(BENCH_ITEMS))
    ap.add_argument("--n_per_bench", type=int, default=400)
    ap.add_argument("--prefix_caching", type=int, default=0)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.5)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import vllm
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
              enable_prefix_caching=bool(a.prefix_caching), limit_mm_per_prompt={"image": 1},
              mm_processor_cache_gb=0, logprobs_mode="processed_logits", seed=0)
    tok = llm.get_tokenizer()
    opt_ids = []
    for s in option_token_strings(16):
        t = tok(s, add_special_tokens=False)["input_ids"]
        assert len(t) == 1, s
        opt_ids.append(t[0])

    rows, per_bench_time = [], {}
    for stem in a.benches:
        hf = {}
        for line in open(os.path.join(a.hf_preds, f"{stem}.jsonl")):
            r = json.loads(line)
            if "lm_option_logits" in r:
                hf[r["item_id"]] = r
        groups = select(stem, hf, a.n_per_bench, a.seed)
        prompts, params, meta = [], [], []
        for (img_path, ctx), its in groups:
            with Image.open(img_path) as im:
                img = im.convert("RGB")
            for it in its:
                opts = CLAIM_OPTIONS if it["qtype"] == "claim" else it["candidates"]
                prompts.append({"prompt": prefix_text(ctx) + suffix_text(it["instruction"], opts, it["qtype"]),
                                "multi_modal_data": {"image": img}})
                # temperature 1 so nothing rescales the logits; one token, never used
                params.append(SamplingParams(max_tokens=1, temperature=1.0, seed=0, logprobs=len(opts),
                                             allowed_token_ids=opt_ids[: len(opts)]))
                meta.append((it, len(opts)))
        t0 = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        per_bench_time[stem] = time.perf_counter() - t0
        for o, (it, k) in zip(outs, meta):
            lp = o.outputs[0].logprobs[0]
            missing = [i for i in range(k) if opt_ids[i] not in lp]
            v = [lp[opt_ids[i]].logprob if opt_ids[i] not in missing else float("-inf") for i in range(k)]
            h = hf[it["item_id"]]["lm_option_logits"]
            rows.append({"item_id": it["item_id"], "bench": stem, "K": k, "label": it["label"],
                         "parent_image_id": it["parent_image_id"], "prompt_tokens": len(o.prompt_token_ids),
                         "vllm_logits": v, "hf_logits": h, "missing_options": len(missing)})
        print(f"{stem}: {len(meta)} questions on {len(groups)} images, {per_bench_time[stem]:.1f}s", flush=True)

    # ------------------------------------------------------------- compare
    def summarise(rs):
        ok = [r for r in rs if not r["missing_options"]]
        dl, tv, flips, acc_h, acc_v, shift = [], [], 0, 0, 0, []
        for r in ok:
            pv, ph = softmax(r["vllm_logits"]), softmax(r["hf_logits"])
            dl.append(max(abs(x - y) for x, y in zip(r["vllm_logits"], r["hf_logits"])))
            # a constant offset leaves the distribution unchanged; report it apart
            d = [x - y for x, y in zip(r["vllm_logits"], r["hf_logits"])]
            shift.append(sum(d) / len(d))
            tv.append(0.5 * sum(abs(x - y) for x, y in zip(pv, ph)))
            av, ah = pv.index(max(pv)), ph.index(max(ph))
            flips += av != ah
            acc_v += av == r["label"]; acc_h += ah == r["label"]
        n = len(ok)
        return {"n": len(rs), "n_missing_options": len(rs) - n,
                "max_abs_logit_diff": quantiles(dl), "mean_logit_offset": quantiles([abs(s) for s in shift]),
                "tv_distance": quantiles(tv), "tv_mean": sum(tv) / n if n else None,
                "argmax_flip_rate": flips / n if n else None, "n_flips": flips,
                "accuracy_hf": acc_h / n if n else None, "accuracy_vllm": acc_v / n if n else None}

    res = {"vllm": vllm.__version__, "model": a.model, "hf_preds": a.hf_preds,
           "prefix_caching": bool(a.prefix_caching), "logprobs_mode": "processed_logits",
           "image_budget": "processor default on both sides", "items": "calibration images, intervention none",
           "seconds": per_bench_time, "overall": summarise(rows),
           "by_bench": {s: summarise([r for r in rows if r["bench"] == s]) for s in a.benches},
           "by_k": {k: summarise([r for r in rows if r["K"] == k]) for k in sorted({r["K"] for r in rows})},
           "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    o = res["overall"]
    print(json.dumps({k: v for k, v in o.items()}, indent=1))
    for s, b in res["by_bench"].items():
        print(f"{s:<11} n={b['n']:<4} flips={b['n_flips']:<3} tv_p95={b['tv_distance'].get('p95', float('nan')):.4f} "
              f"acc hf={b['accuracy_hf']:.3f} vllm={b['accuracy_vllm']:.3f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

"""Sustained load, vLLM side: S2 / S3 on the schedule and images of load_hf.py.

Each group's N requests are submitted to AsyncLLM together at the group's
arrival time; the engine batches across whatever groups are in flight.  A
group's latency runs from its arrival to the last of its N outputs.  Input
processing happens inside the engine, so it is inside the interval, as the HF
side's `prepare_group` is.

    python -m vdm.bench.load_vllm --model $VDM_ROOT/models/merged/a2_s0 \
        --items $VDM_ROOT/work/gqa_sweep/gqa_items.jsonl --prefix_caching 1 \
        --n 8 --rates 2 4 6 8 10 12 --out load_s3_n8.json
"""
from __future__ import annotations

import argparse, asyncio, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.bench.groups import distinct_copy, load_groups, poisson_arrivals, questions, summarise
from vdm.models.prompts import CLAIM_OPTIONS, option_token_strings, prefix_text, suffix_text


async def main_async(a):
    from PIL import Image
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    import vllm

    eng = AsyncLLM.from_engine_args(AsyncEngineArgs(
        model=a.model, max_model_len=8192, gpu_memory_utilization=a.gpu_memory_utilization,
        enable_prefix_caching=bool(a.prefix_caching), limit_mm_per_prompt={"image": 1},
        mm_processor_cache_gb=0, logprobs_mode="processed_logits", seed=0))
    tok = eng.get_tokenizer()
    opt_ids = [tok(s, add_special_tokens=False)["input_ids"][0] for s in option_token_strings(16)]

    base = []
    for path, its in load_groups(a.items, "val", 32):
        with Image.open(path) as im:
            base.append((im.convert("RGB"), questions(its, a.n)))
    name = "S3" if a.prefix_caching else "S2"
    res = {"path": name, "n": a.n, "model": a.model, "vllm": vllm.__version__,
           "prefix_caching": bool(a.prefix_caching), "schedule": "poisson_arrivals(rate, arrivals, seed=0)", "rows": []}
    gidx = 0
    rid = 0

    def take(count):
        nonlocal gidx
        out = []
        for _ in range(count):
            img, qs = base[gidx % len(base)]
            out.append((distinct_copy(img, gidx // len(base)), qs))
            gidx += 1
        return out

    async def one_req(img, q):
        nonlocal rid
        rid += 1
        opts = CLAIM_OPTIONS if q["qtype"] == "claim" else q["candidates"]
        sp = SamplingParams(max_tokens=1, temperature=1.0, seed=0, logprobs=len(opts),
                            allowed_token_ids=opt_ids[: len(opts)])
        last = None
        async for out in eng.generate({"prompt": prefix_text("") + suffix_text(q["instruction"], opts, q["qtype"]),
                                       "multi_modal_data": {"image": img}}, sp, f"r{rid}"):
            last = out
        return last

    async def one_group(img, qs):
        outs = await asyncio.gather(*[one_req(img, q) for q in qs])
        return sum(o.num_cached_tokens or 0 for o in outs), sum(len(o.prompt_token_ids) for o in outs)

    for rate in a.rates:
        for img, qs in take(a.warmup):
            await one_group(img, qs)
        sched = poisson_arrivals(rate, a.arrivals)
        work = take(a.arrivals)
        t0 = time.perf_counter()

        async def paced(arr, img, qs):
            now = time.perf_counter() - t0
            if now < arr:
                await asyncio.sleep(arr - now)
            c, p = await one_group(img, qs)
            return time.perf_counter() - t0, c, p

        done = await asyncio.gather(*[paced(arr, img, qs) for arr, (img, qs) in zip(sched, work)])
        lat = [fin - arr for arr, (fin, _, _) in zip(sched, done)]
        row = summarise(lat, [], sched[0], max(f for f, _, _ in done), rate, a.n)
        row["latencies_s"] = lat
        row["cached_token_frac"] = sum(c for _, c, _ in done) / sum(p for _, _, p in done)
        res["rows"].append(row)
        print(f"{name} N={a.n} offered {rate:5.1f} g/s  achieved {row['achieved_groups_per_s']:5.2f}  "
              f"p50 {row['p50_ms']:8.1f}  p95 {row['p95_ms']:8.1f}  p99 {row['p99_ms']:8.1f} ms  "
              f"cached {row['cached_token_frac']:.3f}", flush=True)

    eng.shutdown()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--prefix_caching", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--arrivals", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()

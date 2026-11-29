"""Sustained load, HF side: S1 as Visual Jev runs today.

Image groups (N natural questions each) arrive on a fixed Poisson schedule
(`groups.poisson_arrivals`); one worker serves them first come first served,
one group at a time, because the current system does not batch across groups.
A group's latency runs from its arrival to the host copy of its last candidate
logits, so queueing is included.  load_vllm.py replays the identical schedule
on the identical images.

The 60 sweep images are reused in turn; each reuse is `groups.distinct_copy`,
one pixel nudged, applied identically on both sides so a cache cannot carry a
previous group's work forward on the vLLM side.  Copies are made before the
clock starts.

    python vdm/bench/load_hf.py --model $VDM_ROOT/models/merged/a2_s0 \
        --items $VDM_ROOT/work/gqa_sweep/gqa_items.jsonl --n 8 --rates 2 4 6 8 10 12 --out load_hf_n8.json
"""
from __future__ import annotations

import argparse, json, os, sys, time

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.bench.groups import distinct_copy, load_groups, poisson_arrivals, questions, summarise
from vdm.models.vdm_model import VDM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--arrivals", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    m = VDM(a.model, with_heads=False)
    base = []
    for path, its in load_groups(a.items, "val", 32):
        with Image.open(path) as im:
            base.append((im.convert("RGB"), questions(its, a.n)))
    res = {"path": "S1", "n": a.n, "model": a.model, "gpu": torch.cuda.get_device_name(0),
           "schedule": "poisson_arrivals(rate, arrivals, seed=0)", "rows": []}
    gidx = 0

    def take(count):
        nonlocal gidx
        out = []
        for _ in range(count):
            img, qs = base[gidx % len(base)]
            out.append((distinct_copy(img, gidx // len(base)), qs))
            gidx += 1
        return out

    for rate in a.rates:
        for img, qs in take(a.warmup):
            m.run_prefix_share_batch(m.prepare_group(img, qs, ""))["lm_option_logits"].cpu()
        sched = poisson_arrivals(rate, a.arrivals)
        work = take(a.arrivals)
        torch.cuda.synchronize()
        lat, waits, fins = [], [], []
        t0 = time.perf_counter()
        for arr, (img, qs) in zip(sched, work):
            now = time.perf_counter() - t0
            if now < arr:
                time.sleep(arr - now)
            start = time.perf_counter() - t0
            m.run_prefix_share_batch(m.prepare_group(img, qs, ""))["lm_option_logits"].cpu()
            fin = time.perf_counter() - t0
            lat.append(fin - arr); waits.append(start - arr); fins.append(fin)
        row = summarise(lat, waits, sched[0], fins[-1], rate, a.n)
        row["latencies_s"] = lat
        res["rows"].append(row)
        print(f"S1 N={a.n} offered {rate:5.1f} g/s  achieved {row['achieved_groups_per_s']:5.2f}  "
              f"p50 {row['p50_ms']:8.1f}  p95 {row['p95_ms']:8.1f}  p99 {row['p99_ms']:8.1f} ms", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

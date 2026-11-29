"""Serving matrix (paper Sec. 7), HF side: paths S0 and S1.

    S0  full sequences, independent, one batch      no prefix reuse
    S1  Visual Jev prefix + suffix batch            reuses the prefix, but _fork
                                                    copies its KV once per question

Images and questions are `groups.load_groups(..., "val", 32)` in that order, the
first N natural questions of each image -- the same selection matrix_vllm.py
times, so the two sides see identical requests.  Nothing is duplicated to
reach N.

Timing boundary (both sides): from a decoded PIL image and the question
records, through preprocessing, transfer, execution and copying the candidate
logits back to the host.  Image decode, disk and network are outside.  Each
group is a new image, so every measurement includes that image's vision encode
and prefill (cold with respect to the image); kernels are warm, after
`--warmup` untimed groups.  Totals are synchronized wall time with no
synchronization inside the path; the S1 phase breakdown is a separate pass with
CUDA events, so its synchronizations do not inflate the totals.

    python vdm/bench/matrix_hf.py --model $VDM_ROOT/models/merged/a2_s0 \
        --items $VDM_ROOT/work/gqa_sweep/gqa_items.jsonl --out hf.json
"""
from __future__ import annotations

import argparse, json, os, sys, time

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.bench.groups import load_groups, questions
from vdm.bench.sweep import timed_prefix_share
from vdm.models.vdm_model import VDM

PATHS = {"S0": "run_independent_batch", "S1": "run_prefix_share_batch"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--phase_groups", type=int, default=20)
    ap.add_argument("--save_logits_n", type=int, default=32)
    a = ap.parse_args()

    m = VDM(a.model, with_heads=False)
    groups = load_groups(a.items, "val", max(a.ns))
    imgs = []
    for path, its in groups:
        with Image.open(path) as im:
            imgs.append((path, im.convert("RGB"), its))
    res = {"model": a.model, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
           "image_budget": "processor default", "n_images": len(imgs), "passes": a.passes,
           "warmup_groups": a.warmup, "runs": [], "phases": [], "logits": {}}

    for N in a.ns:
        for sname, meth in PATHS.items():
            fn = getattr(m, meth)
            for _, img, its in imgs[: a.warmup]:
                fn(m.prepare_group(img, questions(its, N), ""))
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            times, toks = [], []
            for p in range(a.passes):
                for path, img, its in imgs:
                    qs = questions(its, N)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    g = m.prepare_group(img, qs, "")
                    o = fn(g)
                    z = o["lm_option_logits"].cpu()
                    dt = time.perf_counter() - t0
                    times.append(dt)
                    if p == 0:
                        toks.append({"prefix": int(g.prefix_len),
                                     "suffix": [int(s.shape[0]) for s in g.suffix_ids]})
                    if p == 0 and N == a.save_logits_n:
                        for q, i in zip(qs, range(len(qs))):
                            res["logits"].setdefault(sname, {})[q["item_id"]] = z[i, : g.n_options[i]].tolist()
            rec = {"path": sname, "N": N, "times_s": times,
                   "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "peak_over_weights_gib": (torch.cuda.max_memory_allocated() - base_mem) / 2**30,
                   "tokens": toks}
            res["runs"].append(rec)
            s = sorted(times)
            print(f"N={N:<3} {sname}  p50 {1000*s[len(s)//2]:7.1f} ms  p95 {1000*s[int(0.95*(len(s)-1))]:7.1f} ms"
                  f"  {1000*sum(s)/len(s)/N:6.2f} ms/q  peak {rec['peak_alloc_gib']:.2f} GiB", flush=True)

        # S1 phases, CUDA events; a separate pass so its syncs stay out of the totals
        spans = []
        for _, img, its in imgs[a.warmup : a.warmup + a.phase_groups]:
            t = timed_prefix_share(m, img, questions(its, N), "", True)
            spans.append(dict(t.spans))
        keys = sorted({k for s in spans for k in s})
        res["phases"].append({"path": "S1", "N": N, "n_groups": len(spans),
                              "mean_ms": {k: 1000 * sum(s.get(k, 0) for s in spans) / len(spans) for k in keys}})
        print(f"   S1 phases N={N}: " + ", ".join(f"{k} {v:.1f}" for k, v in res["phases"][-1]["mean_ms"].items()),
              flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

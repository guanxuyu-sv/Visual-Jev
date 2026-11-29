"""Visual Jev's own paths on the images vllm_baseline.py times, same protocol.

Uses sweep.py's instrumented paths unchanged, so the code being timed is the
code behind the paper's sweep; only the repeat count differs (the paper used
5 warm images per N, this defaults to 20 for tighter means).
"""
from __future__ import annotations

import argparse, json, os, sys, time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.bench.groups import load_groups, questions
from vdm.bench.sweep import timed_independent, timed_independent_batch, timed_prefix_share
from vdm.models.vdm_model import VDM

PATHS = {
    "independent": lambda m, im, q: timed_independent(m, im, q, ""),
    "independent_batch": lambda m, im, q: timed_independent_batch(m, im, q, ""),
    "prefix_share_batch": lambda m, im, q: timed_prefix_share(m, im, q, "", True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--paths", nargs="+", default=list(PATHS))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--probs_n", type=int, default=8)
    args = ap.parse_args()

    m = VDM(args.model)        # heads attached and processor default budget, as in the paper's sweep
    groups = load_groups(args.items, "val", max(args.ns))
    res = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "model": args.model,
           "repeats": args.repeats, "warmup": args.warmup, "sweep": [], "probs": {}}

    for path, its in groups[: args.repeats + args.warmup]:      # parity reference: independent path
        with Image.open(path) as im:
            img = im.convert("RGB")
        qs = questions(its, args.probs_n)
        with torch.inference_mode():
            g = m.prepare_group(img, qs, "")
            o = m.run_independent(g)
        for i, q in enumerate(qs):
            res["probs"][q["item_id"]] = torch.log_softmax(o["lm_option_logits"][i, : g.n_options[i]].float(), -1).tolist()

    for N in args.ns:
        usable = groups[: args.repeats + args.warmup]
        for pname in args.paths:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            times, tokens = [], []
            for r, (path, its) in enumerate(usable):
                with Image.open(path) as im:
                    img = im.convert("RGB")
                qs = questions(its, N)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                PATHS[pname](m, img, qs)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if r < args.warmup:
                    continue
                times.append(dt)
                tokens.append(int(m.prepare_group(img, qs[:1], "").prefix_ids.shape[0]))
            rec = {"N": N, "path": pname, "times_s": times, "total_s_mean": float(np.mean(times)),
                   "per_question_ms": float(np.mean(times) / N * 1000),
                   "peak_gib": float(torch.cuda.max_memory_allocated() / 2**30), "prefix_tokens_mean": float(np.mean(tokens))}
            res["sweep"].append(rec)
            print(f"N={N:<3} {pname:20s} {rec['total_s_mean']*1000:8.1f} ms ({rec['per_question_ms']:6.1f} ms/q) peak={rec['peak_gib']:.2f} GiB", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

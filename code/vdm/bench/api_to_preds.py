"""Turn decision_api_eval.py outputs into prediction files the calibration study can score.

The APIs return probabilities rounded to two decimals, so a printed 0.00 only
says p < 0.005.  The main files floor every probability at 0.005 (the rounding
bound) before the log; the `_f4` files floor at 1e-4 as a sensitivity check of
how much the NLL of confident misses depends on that choice.

A request can fail (OpenAI refusal on OpenRouter, "Invalid image dimensions"
on TypeSafe).  Reruns append rows, so the last successful row of an item wins.
In the original-item files a failed item is kept as a uniform distribution and
marked `api_failed`, so it counts as an abstention-like guess (NLL log K, never
above a threshold) instead of silently leaving the denominator.  The
reordering files leave failures out; permutation_study only compares orders
that were all answered.

    python vdm/bench/api_to_preds.py --runs <cache>/full --out <dir>
"""
from __future__ import annotations

import argparse, collections, json, math, os

NAMES = {"openrouter": "API_luna", "typesafe": "API_jev"}
STEMS = ["gqa_val", "snli_ve", "textvqa_k8", "tallyqa", "tallyqa_l"]
PERM = ["gqa_val", "snli_ve", "textvqa_k8", "tallyqa"]
FLOORS = {"": 0.005, "_f4": 1e-4}


def latest(path):
    rows = collections.OrderedDict()
    for r in map(json.loads, open(path)):
        if r["item_id"] not in rows or "error" in rows[r["item_id"]]:
            rows[r["item_id"]] = r
    return rows


def convert(r, floor, keep_failed):
    if "error" in r:
        r_err = r["error"]
        if not keep_failed:
            return None
        r = {k: v for k, v in r.items() if k != "error"}            # loaders skip "error" rows
        return r | {"api_failed": True, "api_error": r_err, "lm_option_logits": [0.0] * r["n_options"]}
    return r | {"prob_floor": floor, "lm_option_logits": [math.log(max(p, floor)) for p in r["probs"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory with openrouter/ and typesafe/ outputs")
    ap.add_argument("--out", required=True, help="writes <out>/preds/<sys>/ and <out>/preds_perm/<sys>/")
    a = ap.parse_args()
    summary = {}
    for prov, name in NAMES.items():
        for tag, floor in FLOORS.items():
            for kind, stems, pre in (("preds", STEMS, ""), ("preds_perm", PERM, "perm_")):
                d = os.path.join(a.out, kind, name + tag)
                os.makedirs(d, exist_ok=True)
                for stem in stems:
                    rows = latest(os.path.join(a.runs, prov, pre + stem + ".jsonl"))
                    with open(os.path.join(d, stem + ".jsonl"), "w") as f:
                        for r in rows.values():
                            c = convert(r, floor, kind == "preds")
                            if c is not None:
                                f.write(json.dumps(c) + "\n")
                    if not tag:
                        n_fail = sum("error" in r for r in rows.values())
                        summary.setdefault(name, {})[pre + stem] = {"items": len(rows), "failed": n_fail}
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(os.path.join(a.out, "api_coverage.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

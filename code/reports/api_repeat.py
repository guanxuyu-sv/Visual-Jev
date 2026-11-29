"""Decision-API properties that the calibration study does not measure, from the local API runs.

    repeat     the same original requests sent a second time, unchanged: how
               often the argmax and the returned probabilities stay the same
    bundling   Luna's agreement across the three option reorderings, by how
               many questions shared the request (the reorderings change every
               question's option order in the request at once)
    rounding   share of answered questions whose top probability is printed as
               1.00, and number of distinct top-probability values
    cost       summed usage cost the providers reported, over every request

Reads the outputs of vdm/bench/decision_api_eval.py (the full runs and the
repeat runs) and the reordering item files; writes one small JSON.

    python reports/api_repeat.py --runs <cache>/full --repeat <cache>/repeat \
        --perm_items $VDM_ROOT/work/perm_test --out reports/results/v3/api_repeat.json
"""
from __future__ import annotations

import argparse, collections, glob, json, os

PROVIDERS = {"openrouter": "API_luna", "typesafe": "API_jev"}
REPEAT = ["gqa_val", "snli_ve", "tallyqa"]
STEMS = ["gqa_val", "snli_ve", "textvqa_k8", "tallyqa", "tallyqa_l"]


def ok_rows(path):
    rows = {}
    for r in map(json.loads, open(path)):
        if "error" not in r:
            rows[r["item_id"]] = r
    return rows


def argmax(v):
    return max(range(len(v)), key=v.__getitem__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--repeat", required=True)
    ap.add_argument("--perm_items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"repeat": {}, "bundling": {}, "rounding": {}, "cost": {}}

    for prov, name in PROVIDERS.items():
        res["repeat"][name] = {}
        for stem in REPEAT:
            first = ok_rows(os.path.join(a.runs, prov, stem + ".jsonl"))
            again = ok_rows(os.path.join(a.repeat, prov, stem + ".jsonl"))
            ks = [k for k in again if k in first]
            res["repeat"][name][stem] = {
                "n": len(ks),
                "same_argmax": sum(argmax(first[k]["probs"]) == argmax(again[k]["probs"]) for k in ks) / len(ks),
                "identical_probs": sum(first[k]["probs"] == again[k]["probs"] for k in ks) / len(ks),
                "tv": sum(0.5 * sum(abs(x - y) for x, y in zip(first[k]["probs"], again[k]["probs"]))
                          for k in ks) / len(ks)}

        res["rounding"][name] = {}
        for stem in STEMS:
            tops = [max(r["probs"]) for r in ok_rows(os.path.join(a.runs, prov, stem + ".jsonl")).values()]
            res["rounding"][name][stem] = {"n": len(tops), "top_is_one": sum(t >= 0.995 for t in tops) / len(tops),
                                           "distinct_top": len(set(round(t, 2) for t in tops))}

        cost, n_req = 0.0, 0
        for f in glob.glob(os.path.join(a.runs, prov, "*.raw.jsonl")) + glob.glob(os.path.join(a.repeat, prov, "*.raw.jsonl")):
            for r in map(json.loads, open(f)):
                n_req += 1
                if r["status"] == 200:
                    cost += float(r["response"].get("usage", {}).get("cost", 0) or 0)
        res["cost"][name] = {"usd": cost, "requests": n_req}

    # Luna, three reorderings: is the top option (by value) the same in all three?
    for stem in ("gqa_val", "snli_ve"):
        meta = {}
        for it in map(json.loads, open(os.path.join(a.perm_items, stem + ".jsonl"))):
            meta[it["item_id"]] = (it["meta"]["orig_item_id"], it["candidates"] or None)
        by = collections.defaultdict(list)
        for r in ok_rows(os.path.join(a.runs, "openrouter", "perm_" + stem + ".jsonl")).values():
            oid, cands = meta[r["item_id"]]
            labels = cands if cands else list(range(len(r["probs"])))
            by[oid].append((r["questions_in_request"], labels[argmax(r["probs"])]))
        groups = collections.defaultdict(list)
        for v in by.values():
            if len(v) == 3:
                groups["1" if v[0][0] == 1 else "2-3" if v[0][0] <= 3 else "4+"].append(len({t for _, t in v}) == 1)
        res["bundling"][stem] = {g: {"n": len(x), "consistent": sum(x) / len(x)} for g, x in sorted(groups.items())}

    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""Option-order robustness (paper Sec. 6): each original question with its
options in R fixed random orders.

For every un-intervened item of a benchmark the options are shuffled R times
with a seed derived from the item id, so the permutations are the same on
every rebuild and for every model.  `meta.perm[j]` is the original index of the
option now shown at position j, which is what maps a permuted prediction back
to semantic labels; `label` is the new position of the correct option.
Identity orders are redrawn, so each copy is a real reordering (K=2 has only
one, which then recurs).  SNLI-VE claim items carry their reordered three-way
options in `candidates`, which `prepare_group` now honours.

    python vdm/data/build_permutations.py --items .../gqa_items.jsonl --split val \
        --out .../perm/gqa_val.jsonl
"""
from __future__ import annotations

import argparse, hashlib, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.models.prompts import CLAIM_OPTIONS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--r", type=int, default=3)
    a = ap.parse_args()

    n_in = n_out = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fo:
        for line in open(a.items):
            it = json.loads(line)
            if a.split and it.get("meta", {}).get("split") != a.split:
                continue
            if it["intervention"] != "none":
                continue
            n_in += 1
            opts = list(CLAIM_OPTIONS) if it["qtype"] == "claim" else list(it["candidates"])
            K = len(opts)
            rng = random.Random(int(hashlib.sha1(it["item_id"].encode()).hexdigest()[:12], 16))
            for r in range(a.r):
                perm = list(range(K))
                while perm == list(range(K)):
                    rng.shuffle(perm)
                new = dict(it)
                new["item_id"] = f"{it['item_id']}:perm{r}"
                new["candidates"] = [opts[j] for j in perm]
                new["label"] = perm.index(it["label"])
                new["meta"] = dict(it.get("meta", {}), perm=perm, orig_item_id=it["item_id"])
                fo.write(json.dumps(new) + "\n")
                n_out += 1
    print(f"{n_in} originals -> {n_out} permuted items -> {a.out}")


if __name__ == "__main__":
    main()

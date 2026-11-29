"""Accuracy of each system on the short TallyQA subset, split by whether the
image is a copy of a GQA training image (work/tallyqa/overlap_with_gqa_train.json).
Feeds the contamination note in the paper.

    python reports/tallyqa_overlap_acc.py --out $VDM_ROOT/reports/v3/tallyqa_overlap_acc.json
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vdm import paths

CKPTS = {"M0": ["B1_k"], "M1": ["a2_s0", "a2_s1", "a2_s2"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ov = {f.rsplit(".", 1)[0] for f in json.load(open(paths.under("work", "tallyqa", "overlap_with_gqa_train.json")))}
    res = {"n_overlap_images": len(ov), "per_ckpt": {}, "systems": {}}
    for s, cks in CKPTS.items():
        for c in cks:
            rows = [json.loads(l) for l in open(paths.under("preds", c, "tallyqa.jsonl"))]
            def acc(rs):
                ok = [max(range(len(r["lm_option_logits"])), key=r["lm_option_logits"].__getitem__) == r["label"] for r in rs]
                return sum(ok) / len(ok)
            o = [r for r in rows if r["parent_image_id"] in ov]
            n = [r for r in rows if r["parent_image_id"] not in ov]
            res["per_ckpt"][c] = {"overlap": acc(o), "clean": acc(n), "n_overlap": len(o), "n_clean": len(n)}
        res["systems"][s] = {k: sum(res["per_ckpt"][c][k] for c in cks) / len(cks) for k in ("overlap", "clean")}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["systems"]))


if __name__ == "__main__":
    main()

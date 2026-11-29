"""Evaluation item files for models added in stage D2.

The calibration and decision-stability studies read only un-intervened items, and the permutation study
only test images, so new checkpoints are scored on exactly those and nothing
else:

    work/v3eval/<stem>.jsonl     original items (intervention none), same ids as
                                 the full prediction files, so the calibration study aligns them
    work/perm_test/<stem>.jsonl  the R reorderings of test-image items only

    python vdm/data/build_v3_eval.py
"""
from __future__ import annotations

import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.eval.report import calib_mask

SOURCES = {
    "gqa_val": ("work/gqa_k/gqa_items.jsonl", "val"),
    "snli_ve": ("work/other/snli_ve_test.jsonl", None),
    "textvqa_k8": ("work/other_k8/textvqa_taskood.jsonl", None),
    "tallyqa": ("work/tallyqa/tallyqa.jsonl", None),
}


def main():
    for d in ("v3eval", "perm_test"):
        os.makedirs(paths.under("work", d), exist_ok=True)
    for stem, (rel, split) in SOURCES.items():
        n = 0
        with open(paths.under("work", "v3eval", f"{stem}.jsonl"), "w") as fo:
            for line in open(paths.under(*rel.split("/"))):
                it = json.loads(line)
                if split and it.get("meta", {}).get("split") != split:
                    continue
                if it["intervention"] == "none":
                    fo.write(line if line.endswith("\n") else line + "\n"); n += 1
        rows = [json.loads(l) for l in open(paths.under("work", "perm", f"{stem}.jsonl"))]
        cal = calib_mask([r["parent_image_id"] for r in rows])
        with open(paths.under("work", "perm_test", f"{stem}.jsonl"), "w") as fo:
            for r, c in zip(rows, cal):
                if not c:
                    fo.write(json.dumps(r) + "\n")
        print(f"{stem}: {n} original items, {int((~cal).sum())} test-image reorderings")


if __name__ == "__main__":
    main()

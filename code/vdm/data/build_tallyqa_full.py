"""TallyQA-Choice from the full test set: the larger Task-OOD arm for v3.

The 498-row short subset leaves 160 calibration and 338 test questions, too few
to say whether a frozen 5% threshold holds.  This builds the same Choice task
from shards of the full TallyQA test release (vikhyatk/tallyqa-test), which
keeps TallyQA's natural count distribution (mostly 0-4) and several questions
per image, so it is reported as its own benchmark, `tallyqa_l`, never pooled
with the count-balanced short subset.

Options follow build_tallyqa.build_options: the counts nearest the gold among
those that occur as answers, K=6.

Training never saw TallyQA, but its Visual Genome images can coincide with the
GQA images the answer-SFT runs trained on.  The release carries no image ids,
so every image is compared by size and a 64-bit difference hash against the
training images; anything within `--max_hamming` is dropped and counted.

    python vdm/data/build_tallyqa_full.py --parquet '$VDM_ROOT/data/tallyqa_test/data/*.parquet' \
        --exclude_dirs $VDM_ROOT/work/gqa_full/images/train $VDM_ROOT/work/gqa_k/images/train
"""
from __future__ import annotations

import argparse, collections, glob, io, json, os, random, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.data.build_tallyqa import build_options
from vdm.data.schema import Item, stable_id, write_jsonl


def dhash(im) -> int:
    g = im.convert("L").resize((9, 8))
    px = list(g.getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=paths.under("data", "tallyqa_test", "data", "*.parquet"))
    ap.add_argument("--out", default=paths.under("work", "tallyqa_l"))
    ap.add_argument("--exclude_dirs", nargs="*", default=[])
    ap.add_argument("--max_hamming", type=int, default=6)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    import pyarrow.parquet as pq
    from PIL import Image

    # training images, indexed by size so each lookup compares a handful
    seen = collections.defaultdict(list)
    n_ex = 0
    for d in a.exclude_dirs:
        for f in os.listdir(d):
            with Image.open(os.path.join(d, f)) as im:
                seen[im.size].append(dhash(im))
            n_ex += 1
    print(f"{n_ex} training images indexed for overlap")

    rows = []
    for f in sorted(glob.glob(a.parquet)):
        for b in pq.ParquetFile(f).iter_batches(batch_size=64):
            rows.extend(b.to_pylist())
    gold_set = sorted({int(q["answer"]) for r in rows for q in r["qa"]})
    rng = random.Random(a.seed)
    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    items, stats = [], collections.Counter()
    for i, r in enumerate(rows):
        im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        h = dhash(im)
        if any(bin(h ^ x).count("1") <= a.max_hamming for x in seen.get(im.size, [])):
            stats["images_dropped_overlap"] += 1
            stats["questions_dropped_overlap"] += len(r["qa"])
            continue
        pid = f"tallyl_{i:05d}"
        path = os.path.join(img_dir, f"{pid}.jpg")
        if not os.path.exists(path):
            im.save(path, quality=95)
        stats["images"] += 1
        for j, q in enumerate(r["qa"]):
            gold = int(q["answer"])
            opts = build_options(gold, a.k, rng, gold_set)
            if opts is None:
                stats["skipped_no_options"] += 1
                continue
            base = stable_id("tallyqa_l", i, j, q["question"])
            items.append(Item(
                item_id=base + ":orig", base_id=base, source="tallyqa",
                task_family="tallyqa_choice", qtype="choice",
                image_path=path, parent_image_path=path, parent_image_id=pid,
                question_id=f"{i}_{j}", shared_context="",
                instruction=str(q["question"]).strip(),
                candidates=opts, label=opts.index(str(gold)),
                answerable=1, decision_supervised=1,
                intervention="none", intervention_chain=[],
                meta={"split": "test", "gold_count": gold, "is_simple": bool(q["is_simple"]),
                      "data_source": q["data_source"], "subset": "full_test_natural"},
            ))
            stats["questions"] += 1
            stats["simple" if q["is_simple"] else "complex"] += 1
    write_jsonl(os.path.join(a.out, "tallyqa_l.jsonl"), items)
    json.dump(dict(stats), open(os.path.join(a.out, "build_stats.json"), "w"), indent=1)
    print(json.dumps(dict(stats), indent=1))
    print(f"wrote {len(items)} items -> {a.out}")


if __name__ == "__main__":
    main()

"""One explicit manifest of what every number rests on.

For each system the calibration and serving scripts read, it records the checkpoint (config,
adapter hash, last training step), the corpus it was trained on, the readout,
and for each benchmark the prediction file's hash and the item, image, K and
label counts of the original items split into calibration and test.  Evaluation
reads the readout from here; nothing is chosen by a fuzzy name match.

Hashes are sha256 of the file bytes, so a rerun that changes a single logit
shows up as a different prediction file.

    python vdm/eval/manifest.py --code_commit $(git rev-parse HEAD) \
        --out $VDM_ROOT/reports/v3/manifest.json
"""
from __future__ import annotations

import argparse, collections, hashlib, json, os, platform, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.eval.benchmarks import BENCHMARKS
from vdm.eval.calibration_study import SYSTEMS
from vdm.eval.report import calib_mask

ITEM_FILES = {
    "gqa_val": "work/gqa_k/gqa_items.jsonl",
    "snli_ve": "work/other/snli_ve_test.jsonl",
    "textvqa_k8": "work/other_k8/textvqa_taskood.jsonl",
    "tallyqa": "work/tallyqa/tallyqa.jsonl",
}
MODELS = ["Qwen3-VL-4B-Instruct", "Qwen3-VL-8B-Instruct"]

# Recorded once here rather than rediscovered per table.
KNOWN_ISSUES = [
    "image budget: train.py and sweep.py set processor.image_processor.max_pixels=200704, "
    "which transformers 5.17 ignores (the processor reads size['longest_edge']).  Every "
    "HF training, prediction and latency run therefore used the processor default "
    "(longest_edge=16777216), i.e. native resolution: 500x500 GQA images get 256 visual "
    "tokens, not the 196 the paper states.  vLLM's default is the same, so the paths "
    "agree with each other; the paper's stated budget does not match what ran.",
    "venv: $VDM_ROOT/venv no longer imports transformers (safetensors 0.5.3 < "
    "0.8.0).  venv-visualjev carries the same torch/transformers/peft and works.",
    "B1 (gqa_full corpus, 14435 GQA rows) and B1_k (gqa_k, 12633) are different item "
    "sets.  Only B1_k lines up with the a2/a2k/b2k predictions and is M0.",
    "a2 (released adapter) trained on K in {2,4}; a2k and b2k on the varied-K corpus.  "
    "Head-vs-LM-head attribution uses b2k vs a2k only.",
    "textvqa (K=4, superseded) and textvqa_k8 report files coexist; only textvqa_k8 is used.",
]


def sha256(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def pkg_versions() -> dict:
    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "safetensors", "numpy"):
        try:
            out[name] = __import__(name).__version__
        except Exception as e:                  # record, do not hide
            out[name] = f"unavailable: {type(e).__name__}"
    return out


def describe_preds(path: str) -> dict:
    rows = [json.loads(l) for l in open(path)]
    errs = sum("error" in r for r in rows)
    orig = [r for r in rows if r.get("intervention") == "none"]
    cal = calib_mask([r["parent_image_id"] for r in orig])
    def part(sel):
        rs = [r for r, c in zip(orig, cal) if c == sel]
        return {"n_items": len(rs), "n_images": len({r["parent_image_id"] for r in rs}),
                "K": dict(sorted(collections.Counter(r["n_options"] for r in rs).items())),
                "label": dict(sorted(collections.Counter(r["label"] for r in rs).items()))}
    return {"sha256": sha256(path), "n_rows": len(rows), "n_errors": errs,
            "n_original": len(orig), "calibration": part(True), "test": part(False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code_commit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    man = {"code_commit": a.code_commit, "vdm_root": paths.ROOT, "env": pkg_versions(),
           "split": "calib_mask(frac=0.3, salt='vdm-calib') on parent_image_id; test = the rest",
           "known_issues": KNOWN_ISSUES, "models": {}, "item_files": {}, "systems": {}}

    for m in MODELS:
        d = paths.under("models", m)
        if os.path.isdir(d):
            man["models"][m] = {"config_sha256": sha256(os.path.join(d, "config.json")),
                                "weights": sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))}
    for stem, rel in ITEM_FILES.items():
        f = paths.under(*rel.split("/"))
        man["item_files"][stem] = {"path": f, "sha256": sha256(f)}

    for sname, (subs, readout) in SYSTEMS.items():
        entry = {"readout": readout, "ckpts": {}}
        for sub in subs:
            run = paths.under("runs", sub)
            c = {"preds": {}}
            if os.path.isdir(run):
                cfg = json.load(open(os.path.join(run, "config.json")))
                last = None
                for line in open(os.path.join(run, "train_log.jsonl")):
                    last = json.loads(line)
                c["run"] = {k: cfg.get(k) for k in ("variant", "tag", "readout", "model", "train_items",
                                                     "steps", "batch_size", "lr", "lora_r", "lora_alpha",
                                                     "seed", "max_pixels", "use_masked", "unknown_slot")}
                c["run"]["final_step"] = last.get("step") if last else None
                ad = os.path.join(run, "lora", "adapter_model.safetensors")
                if os.path.exists(ad):
                    c["run"]["adapter_sha256"] = sha256(ad)
            else:
                c["run"] = None          # an untrained backbone: B1_k, B1_8b
            for _, stem, _ in BENCHMARKS:
                f = paths.under("preds", sub, f"{stem}.jsonl")
                c["preds"][stem] = describe_preds(f) if os.path.exists(f) else None
            entry["ckpts"][sub] = c
        man["systems"][sname] = entry
        print("described", sname, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

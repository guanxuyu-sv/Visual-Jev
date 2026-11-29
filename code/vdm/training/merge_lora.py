"""Fold a run's LoRA deltas into the backbone and save a plain checkpoint.

vLLM's first-round check (plan 4.1) loads one ordinary weight directory, so the
answer-SFT adapter is merged once here.  This is a convenience for the check,
not a claim that dynamic LoRA serving cannot work.  The processor files are
copied alongside so the directory loads on its own.

    python vdm/training/merge_lora.py --ckpt $VDM_ROOT/runs/a2_s0 \
        --out $VDM_ROOT/models/merged/a2_s0
"""
from __future__ import annotations

import argparse, json, os, sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="run directory holding lora/")
    ap.add_argument("--model", default=paths.MODEL)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    base = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, os.path.join(a.ckpt, "lora")).merge_and_unload()
    merged.save_pretrained(a.out)
    AutoProcessor.from_pretrained(a.model).save_pretrained(a.out)
    json.dump({"base": a.model, "ckpt": a.ckpt, "dtype": "bfloat16"},
              open(os.path.join(a.out, "merged_from.json"), "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

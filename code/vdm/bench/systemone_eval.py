"""Path S4: the same questions through vLLM's native /v1/systemone.

The endpoint builds its own prompt from the model's chat template (the
decision API's state + question wording, read at the token after
"<|im_start|>assistant\\n"), not Visual Jev's "Answer:" prompt.  So this row
measures the served interface as it is, and for the answer-SFT weights it is
also a template-mismatch check: the adapter was trained to answer at
"Answer:", not here.  It is reported beside S0-S3, never folded into them.

All original items of each benchmark are sent, one request per image with
that image's questions together (the endpoint's multi-question form).  The
returned option probabilities are written in the prediction-file schema, with
`lm_option_logits` = log p in candidate order, so the calibration study scores them with the
same split, TS and bootstrap as every other system (log-probabilities differ
from logits by a per-row constant, which leaves the softmax and TS unchanged).

    python -m vdm.bench.systemone_eval --url http://127.0.0.1:8100 --model qwen3-vl-4b \
        --out_dir $VDM_ROOT/preds/S4_B1_k
"""
from __future__ import annotations

import argparse, base64, collections, json, math, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.models.prompts import CLAIM_OPTIONS

STATE = "Answer from the attached image."     # as in the October validation
ITEMS = {"gqa_val": "work/v3eval/gqa_val.jsonl", "snli_ve": "work/v3eval/snli_ve.jsonl",
         "textvqa_k8": "work/v3eval/textvqa_k8.jsonl", "tallyqa": "work/v3eval/tallyqa.jsonl"}
KEEP = ["item_id", "base_id", "parent_image_id", "source", "task_family", "qtype",
        "intervention", "label", "answerable"]


def data_url(path):
    raw = open(path, "rb").read()
    kind = "png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else "jpeg"
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8100")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--stems", nargs="+", default=list(ITEMS))
    a = ap.parse_args()
    import httpx

    os.makedirs(a.out_dir, exist_ok=True)
    timing = {}
    with httpx.Client(timeout=600) as cl:
        for stem in a.stems:
            by_img = collections.defaultdict(list)
            for line in open(paths.under(*ITEMS[stem].split("/"))):
                it = json.loads(line)
                by_img[it["image_path"]].append(it)
            rows, lat, n_err = [], [], 0
            for gi, (img, its) in enumerate(by_img.items()):
                qs = {}
                for i, it in enumerate(its):
                    opts = CLAIM_OPTIONS if it["qtype"] == "claim" else it["candidates"]
                    qs[f"q{i}"] = {"type": "choice", "instructions": it["instruction"],
                                   "criteria": {o: None for o in opts}}
                body = {"model": a.model, "state": STATE, "images": [data_url(img)], "questions": qs}
                t0 = time.perf_counter()
                r = cl.post(a.url + "/v1/systemone", json=body)
                lat.append({"n": len(its), "s": time.perf_counter() - t0})
                if r.status_code != 200:
                    n_err += 1
                    for it in its:
                        rows.append({"item_id": it["item_id"], "error": f"HTTP {r.status_code}: {r.text[:200]}"})
                    continue
                out = r.json()
                for i, it in enumerate(its):
                    opts = CLAIM_OPTIONS if it["qtype"] == "claim" else it["candidates"]
                    ans = out["answers"][f"q{i}"]
                    diag = out.get("diagnostics", {}).get(f"q{i}", {})
                    p = [max(float(ans["probabilities"][o]), 1e-12) for o in opts]
                    rows.append({**{k: it[k] for k in KEEP}, "n_options": len(opts),
                                 "lm_option_logits": [math.log(x) for x in p],
                                 "label_mass": diag.get("label_mass"),
                                 "argmax_is_label": diag.get("argmax_is_label")})
                if gi % 200 == 0:
                    print(f"  {stem}: {gi}/{len(by_img)} images", flush=True)
            with open(os.path.join(a.out_dir, f"{stem}.jsonl"), "w") as fo:
                for r_ in rows:
                    fo.write(json.dumps(r_) + "\n")
            s = sorted(x["s"] for x in lat)
            timing[stem] = {"requests": len(lat), "http_errors": n_err, "p50_s": s[len(s) // 2],
                            "p95_s": s[int(0.95 * (len(s) - 1))], "mean_questions_per_request":
                            sum(x["n"] for x in lat) / len(lat)}
            print(f"{stem}: {len(rows)} rows, {n_err} failed requests, p50 {timing[stem]['p50_s']*1000:.0f} ms", flush=True)
    tf = os.path.join(a.out_dir, "timing.json")
    old = json.load(open(tf)) if os.path.exists(tf) else {}
    json.dump({**old, **timing}, open(tf, "w"), indent=1)


if __name__ == "__main__":
    main()

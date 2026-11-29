"""Execution drift (paper Sec. 6): does the deployed accept/review decision change
when the same checkpoint runs on another execution path?

The temperature and the 5%/10% thresholds are the calibration study's frozen ts_local values
for that checkpoint and benchmark; nothing is refitted per path.  For each pair
of paths over the same questions it reports the argmax flip rate and the
accept-flip rate (accepted on one path, sent to review on the other), the
quantity a deployment would actually notice.

Two sources, both already on disk:
  matrix  stage_b_matrix hf.json / s2.json / s3.json -- S0..S3 at N=32 on the
          GQA sweep images, merged a2_s0 weights (thresholds: a2_s0 / gqa_val)
  parity  stage_b parity_<ckpt>_apc{0,1}.json -- HF vs vLLM with APC off and
          on, calibration images of all four benchmarks, B1_k and a2_s0

    python vdm/eval/drift_decisions.py --stage_c .../stage_c.json --v3 $VDM_ROOT/reports/v3 --out drift.json
"""
from __future__ import annotations

import argparse, itertools, json, os

import numpy as np

TARGETS = ["0.05", "0.1"]


def p_max(z, t):
    z = np.asarray(z, float) / t
    e = np.exp(z - z.max())
    p = e / e.sum()
    return int(p.argmax()), float(p.max())


def compare(paths: dict[str, dict], ids, T, thr):
    out = {}
    for a, b in itertools.combinations(paths, 2):
        am, ac, n = 0, {t: 0 for t in TARGETS}, 0
        for i in ids:
            if i not in paths[a] or i not in paths[b]:
                continue
            ka, ca = p_max(paths[a][i], T)
            kb, cb = p_max(paths[b][i], T)
            n += 1
            am += ka != kb
            for t in TARGETS:
                ac[t] += (ca >= thr[t]) != (cb >= thr[t])
        out[f"{a} vs {b}"] = {"n": n, "argmax_flip_rate": am / n,
                              **{f"accept_flip@{t}": ac[t] / n for t in TARGETS},
                              "n_argmax_flips": am, **{f"n_accept_flips@{t}": ac[t] for t in TARGETS}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_c", required=True)
    ap.add_argument("--v3", required=True, help="reports/v3 directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = json.load(open(a.stage_c))
    res = {"protocol": "calibration-study ts_local T and thresholds, frozen; flips between execution paths", "matrix": {}, "parity": {}}

    def frozen(ckpt, stem):
        pc = sc["per_ckpt"][ckpt]["ts_local"][stem]
        return pc["temperature"], {t: pc["selective"][t]["threshold"] for t in TARGETS}

    # ------------------------------------------------ matrix: S0..S3, N=32
    m = os.path.join(a.v3, "stage_b_matrix")
    hf = json.load(open(os.path.join(m, "hf.json")))["logits"]
    s2 = json.load(open(os.path.join(m, "s2.json")))["logits"]["S2"]
    s3 = json.load(open(os.path.join(m, "s3.json")))["logits"]["S3"]
    paths = {"S0": hf["S0"], "S1": hf["S1"], "S2": s2, "S3": s3}
    T, thr = frozen("a2_s0", "gqa_val")
    res["matrix"] = {"ckpt": "a2_s0 (merged)", "benchmark_thresholds": "gqa_val", "T": T, "thresholds": thr,
                     "pairs": compare(paths, sorted(hf["S0"]), T, thr)}

    # ------------------------------------------------ parity: HF vs vLLM APC off/on
    for ckpt in ("B1_k", "a2_s0"):
        runs = {apc: json.load(open(os.path.join(a.v3, "stage_b", f"parity_{ckpt}_apc{apc}.json")))["rows"]
                for apc in (0, 1)}
        res["parity"][ckpt] = {}
        for stem in sorted({r["bench"] for r in runs[0]}):
            hfp = {r["item_id"]: r["hf_logits"] for r in runs[0] if r["bench"] == stem}
            v0 = {r["item_id"]: r["vllm_logits"] for r in runs[0] if r["bench"] == stem and not r["missing_options"]}
            v1 = {r["item_id"]: r["vllm_logits"] for r in runs[1] if r["bench"] == stem and not r["missing_options"]}
            T, thr = frozen(ckpt, stem)
            res["parity"][ckpt][stem] = compare({"HF": hfp, "vLLM-APCoff": v0, "vLLM-APCon": v1},
                                                sorted(hfp), T, thr)

    json.dump(res, open(a.out, "w"), indent=1)
    print("matrix (a2_s0 merged, GQA sweep, N=32):")
    for k, v in res["matrix"]["pairs"].items():
        print(f"  {k:<10} n={v['n']}  argmax {v['n_argmax_flips']}  accept@5% {v['n_accept_flips@0.05']} "
              f"({v['accept_flip@0.05']:.4f})  accept@10% {v['n_accept_flips@0.1']} ({v['accept_flip@0.1']:.4f})")
    for ckpt, d in res["parity"].items():
        print(f"parity {ckpt}:")
        for stem, pairs in d.items():
            for k, v in pairs.items():
                print(f"  {stem:<11} {k:<26} n={v['n']:<5} argmax {v['n_argmax_flips']:<3} "
                      f"accept@5% {v['n_accept_flips@0.05']:<3} accept@10% {v['n_accept_flips@0.1']}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

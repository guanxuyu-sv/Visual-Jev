"""Option-order robustness of the calibration-study systems (paper Sec. 6).

Each test question is scored in its original order and in R reorderings
(build_permutations.py), every copy mapped back to semantic labels.  The
temperature and the 5%/10% thresholds are the ones the calibration study fitted on the
original calibration images (ts_local) and are not refitted per order, so this
measures what a deployed, frozen system would do when the options arrive in a
different order.

    consistency      all R+1 copies pick the same semantic answer
    tv_to_orig       total variation between the original and a reordered
                     semantic distribution, averaged over the R copies
    accept_flip@t    the frozen threshold accepts one copy and sends another
                     to review
    position_bias    how often the chosen position is the first one, against
                     the 1/K a position-blind model would give

    python vdm/eval/permutation_study.py --stage_c $VDM_ROOT/reports/v3/stage_c.json \
        --perm_preds $VDM_ROOT/preds_perm --out $VDM_ROOT/reports/v3/permutation.json
"""
from __future__ import annotations

import argparse, collections, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.eval import metrics as M
from vdm.eval.report import calib_mask

STEMS = ["gqa_val", "snli_ve", "textvqa_k8", "tallyqa"]
CKPTS = {"M0": ["B1_k"], "M1": ["a2_s0", "a2_s1", "a2_s2"],
         **{f"D_{v}": [f"d2_c_{v}_s{i}" for i in range(3)] for v in ("full", "ce", "brier", "ce_perm")},
         "API_luna": ["API_luna"], "API_jev": ["API_jev"]}
TARGETS = ["0.05", "0.1"]


def read(path):
    # failed API requests are uniform placeholders in preds/; never compare them across orders
    return {r["item_id"]: r for r in map(json.loads, open(path))
            if "lm_option_logits" in r and not r.get("api_failed")}


def probs(z, t):
    z = np.asarray(z, dtype=float) / t
    z = np.exp(z - z.max())
    return z / z.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_c", required=True)
    ap.add_argument("--perm_items", default=paths.under("work", "perm"))
    ap.add_argument("--perm_preds", default=paths.under("preds_perm"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=500)
    a = ap.parse_args()
    sc = json.load(open(a.stage_c))
    res = {"protocol": "test images only; T and thresholds frozen from the calibration study's ts_local", "per_ckpt": {}, "systems": {}}

    for sname, subs in CKPTS.items():
        for sub in subs:
            res["per_ckpt"][sub] = {}
            for stem in STEMS:
                pf = os.path.join(a.perm_preds, sub, f"{stem}.jsonl")
                if not os.path.exists(pf):
                    continue
                orig = read(paths.under("preds", sub, f"{stem}.jsonl"))
                perm = read(pf)
                meta = {}
                for it in map(json.loads, open(os.path.join(a.perm_items, f"{stem}.jsonl"))):
                    meta[it["item_id"]] = (it["meta"]["orig_item_id"], it["meta"]["perm"])
                copies = collections.defaultdict(list)          # orig id -> [(perm, row)]
                for pid, r in perm.items():
                    if pid not in meta:
                        continue
                    oid, pm = meta[pid]
                    copies[oid].append((pm, r))
                pc = sc["per_ckpt"][sub]["ts_local"][stem]
                T = pc["temperature"]
                thr = {t: pc["selective"][t]["threshold"] for t in TARGETS}

                rows = []
                for oid, cps in copies.items():
                    o = orig.get(oid)
                    if o is None or o["intervention"] != "none":
                        continue
                    if calib_mask([o["parent_image_id"]])[0]:
                        continue
                    ps = [probs(o["lm_option_logits"], T)]
                    first = []
                    for pm, r in sorted(cps, key=lambda x: x[1]["item_id"]):
                        p = probs(r["lm_option_logits"], T)
                        sem = np.zeros_like(p); sem[pm] = p             # position j shows option pm[j]
                        ps.append(sem)
                        first.append(int(np.argmax(p) == 0))
                    am = [int(np.argmax(p)) for p in ps]
                    conf = [float(p.max()) for p in ps]
                    y = o["label"]
                    rows.append({
                        "parent": o["parent_image_id"], "K": len(ps[0]),
                        "consistent": int(len(set(am)) == 1),
                        "tv": float(np.mean([0.5 * np.abs(p - ps[0]).sum() for p in ps[1:]])),
                        "acc_orig": int(am[0] == y), "acc_perm": float(np.mean([x == y for x in am[1:]])),
                        "nll_orig": -np.log(max(ps[0][y], 1e-12)),
                        "nll_perm": float(np.mean([-np.log(max(p[y], 1e-12)) for p in ps[1:]])),
                        "first_pos": float(np.mean(first)),
                        **{f"flip@{t}": int(len({c >= thr[t] for c in conf}) > 1) for t in TARGETS},
                    })
                if not rows:
                    continue
                cl = [r["parent"] for r in rows]
                out = {"n": len(rows), "n_copies": len(next(iter(copies.values()))),
                       "first_position_chance": float(np.mean([1 / r["K"] for r in rows]))}
                for k in ["consistent", "tv", "acc_orig", "acc_perm", "nll_orig", "nll_perm", "first_pos"] + \
                         [f"flip@{t}" for t in TARGETS]:
                    v = np.array([r[k] for r in rows], dtype=float)
                    pt, lo, hi = M.cluster_bootstrap_ci(lambda ix: float(v[ix].mean()), cl, n_boot=a.n_boot)
                    out[k] = {"mean": pt, "ci": [lo, hi]}
                res["per_ckpt"][sub][stem] = out
            print("scored", sub, flush=True)

        subs = [s for s in subs if res["per_ckpt"].get(s)]
        if not subs:
            continue
        # seed mean per system
        agg = {}
        for stem in STEMS:
            got = [res["per_ckpt"][s][stem] for s in subs if stem in res["per_ckpt"].get(s, {})]
            if got:
                agg[stem] = {k: float(np.mean([g[k]["mean"] for g in got]))
                             for k in got[0] if isinstance(got[0][k], dict)}
                agg[stem]["n"] = got[0]["n"]
                agg[stem]["first_position_chance"] = got[0]["first_position_chance"]
        res["systems"][sname] = agg

    json.dump(res, open(a.out, "w"), indent=1)
    for sname, agg in res["systems"].items():
        for stem, r in agg.items():
            print(f"{sname:<3} {stem:<11} n={r['n']:<5} consistent {r['consistent']:.3f}  tv {r['tv']:.3f}  "
                  f"acc {r['acc_orig']:.3f}->{r['acc_perm']:.3f}  nll {r['nll_orig']:.3f}->{r['nll_perm']:.3f}  "
                  f"flip@5% {r['flip@0.05']:.3f} @10% {r['flip@0.1']:.3f}  "
                  f"first {r['first_pos']:.3f} (chance {r['first_position_chance']:.3f})")
    print("wrote", a.out)


if __name__ == "__main__":
    main()

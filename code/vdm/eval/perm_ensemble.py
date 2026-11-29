"""A cheap baseline for the order instability found in the paper's Sec. 6: average the
semantic distribution over the original order and its R reorderings.

Each copy is temperature-scaled with the calibration study's frozen ts_local T, mapped back
to semantic labels, and the R+1 distributions are averaged.  The 5%/10%
thresholds are refitted on the averaged calibration distributions (calibration
images only), then read on test.  The comparison row is the single-order
system with its own frozen thresholds (M3 in calibration_study.py).  Inference cost is
R+1 times the single order; nothing is retrained.

    python vdm/eval/perm_ensemble.py --stage_c .../stage_c.json --out .../perm_ensemble.json
"""
from __future__ import annotations

import argparse, collections, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.eval import metrics as M
from vdm.eval.report import calib_mask
from vdm.eval.permutation_study import CKPTS, STEMS, probs, read

TARGETS = [0.05, 0.10]


def score(P, y, cal, parents):
    conf, cor = P.max(1), (P.argmax(1) == y).astype(float)
    t = ~cal
    out = {"accuracy": float(cor[t].mean()),
           "nll": float(-np.log(np.clip(P[t, :][np.arange(t.sum()), y[t]], 1e-12, 1)).mean()),
           "brier": M.brier(P[t], y[t]), "ece15": M.ece(P[t], y[t]), "aurc": M.aurc(conf[t], cor[t])}
    for tr in TARGETS:
        thr = M.threshold_for_risk(conf[cal], cor[cal], tr)
        r = M.apply_threshold(conf[t], cor[t], thr)
        out[f"cov@{tr}"], out[f"risk@{tr}"] = r["coverage"], r["selective_risk"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_c", required=True)
    ap.add_argument("--perm_items", default=paths.under("work", "perm"))
    ap.add_argument("--perm_preds", default=paths.under("preds_perm"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = json.load(open(a.stage_c))
    res = {"per_ckpt": {}, "systems": {}}

    for sname, subs in CKPTS.items():
        for sub in subs:
            res["per_ckpt"][sub] = {}
            for stem in STEMS:
                orig = read(paths.under("preds", sub, f"{stem}.jsonl"))
                perm = read(os.path.join(a.perm_preds, sub, f"{stem}.jsonl"))
                meta = {it["item_id"]: (it["meta"]["orig_item_id"], it["meta"]["perm"])
                        for it in map(json.loads, open(os.path.join(a.perm_items, f"{stem}.jsonl")))}
                copies = collections.defaultdict(list)
                for pid, r in perm.items():
                    oid, pm = meta[pid]
                    copies[oid].append((pm, r))
                T = sc["per_ckpt"][sub]["ts_local"][stem]["temperature"]
                ids = sorted(i for i in copies if i in orig and orig[i]["intervention"] == "none")
                K = max(len(orig[i]["lm_option_logits"]) for i in ids)
                single, ens = np.zeros((len(ids), K)), np.zeros((len(ids), K))
                y = np.array([orig[i]["label"] for i in ids])
                parents = [orig[i]["parent_image_id"] for i in ids]
                for n, i in enumerate(ids):
                    p0 = probs(orig[i]["lm_option_logits"], T)
                    k = len(p0)
                    single[n, :k] = p0
                    acc = p0.copy()
                    for pm, r in copies[i]:
                        p = probs(r["lm_option_logits"], T)
                        sem = np.zeros(k); sem[pm] = p
                        acc += sem
                    ens[n, :k] = acc / (1 + len(copies[i]))
                cal = calib_mask(parents)
                res["per_ckpt"][sub][stem] = {"single_ts": score(single, y, cal, parents),
                                              "perm_avg_ts": score(ens, y, cal, parents)}
            print("scored", sub, flush=True)
        agg = {}
        for stem in STEMS:
            agg[stem] = {v: {m: float(np.mean([res["per_ckpt"][s][stem][v][m] for s in subs]))
                             for m in res["per_ckpt"][subs[0]][stem][v]}
                         for v in ("single_ts", "perm_avg_ts")}
        agg["macro"] = {v: {m: float(np.mean([agg[s][v][m] for s in STEMS])) for m in agg[STEMS[0]][v]}
                        for v in ("single_ts", "perm_avg_ts")}
        res["systems"][sname] = agg

    json.dump(res, open(a.out, "w"), indent=1)
    cols = ["accuracy", "nll", "brier", "ece15", "aurc", "cov@0.05", "risk@0.05", "cov@0.1", "risk@0.1"]
    print(f"{'sys':<4}{'bench':<12}{'variant':<13}" + "".join(f"{c:>10}" for c in cols))
    for sname, agg in res["systems"].items():
        for stem in STEMS + ["macro"]:
            for v in ("single_ts", "perm_avg_ts"):
                print(f"{sname:<4}{stem:<12}{v:<13}" + "".join(f"{agg[stem][v][c]:>10.3f}" for c in cols))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

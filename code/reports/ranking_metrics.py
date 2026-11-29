"""Ranking quality with accuracy taken out, for the claims about error ranking.

AURC falls whenever accuracy rises, even if the confidences rank errors no
better, so it cannot by itself show that a model "ranks errors better".  Two
measures that discount accuracy are added here, on the same test images and
with the same frozen task-local temperatures as the calibration study:

    e_aurc  AURC minus the AURC of a perfect ranking at the same accuracy
            (Geifman et al., 2019); still mildly accuracy-sensitive
    auroc   probability that a correct answer is more confident than a wrong
            one; independent of accuracy by construction

Paired image-cluster bootstrap intervals are given for answer SFT against the
original backbone.

    python reports/ranking_metrics.py --stage_c $VDM_ROOT/reports/v3/stage_c_all_tl.json \
        --out $VDM_ROOT/reports/v3/ranking_metrics.json
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vdm import paths
from vdm.eval import metrics as M
from vdm.eval.calibration_study import load

STEMS = ["gqa_val", "snli_ve", "textvqa_k8", "tallyqa_l"]
SYSTEMS = {"M0": ["B1_k"], "M1": ["a2_s0", "a2_s1", "a2_s2"],
           "D_full": [f"d2_c_full_s{i}" for i in range(3)], "D_ce": [f"d2_c_ce_s{i}" for i in range(3)],
           "D_brier": [f"d2_c_brier_s{i}" for i in range(3)], "D_ceperm": [f"d2_c_ce_perm_s{i}" for i in range(3)],
           "M0_8b": ["B1_8b"], "M1_8b": [f"a2_8b_s{i}" for i in range(3)],
           "API_luna": ["API_luna"], "API_jev": ["API_jev"]}


def aurc(conf, cor, w):
    """Weighted step AURC, as in calibration_study.w_aurc, for one weight row."""
    o = np.argsort(-conf, kind="mergesort")
    wo, c = w[o], cor[o]
    cw = np.cumsum(wo)
    risk = 1.0 - np.cumsum(wo * c) / np.clip(cw, 1e-12, None)
    return float(np.sum(risk * wo / cw[-1]))


def auroc(conf, cor, w):
    """Weighted AUROC of confidence for correct (1) vs wrong (0), ties half."""
    o = np.argsort(conf, kind="mergesort")
    s, c, wo = conf[o], cor[o], w[o]
    wn = np.where(c == 0, wo, 0.0)
    wp = np.where(c == 1, wo, 0.0)
    # group ties
    _, start = np.unique(s, return_index=True)
    bounds = list(start) + [len(s)]
    below_neg, num = 0.0, 0.0
    for a, b in zip(bounds[:-1], bounds[1:]):
        gp, gn = wp[a:b].sum(), wn[a:b].sum()
        num += gp * (below_neg + 0.5 * gn)
        below_neg += gn
    den = wp.sum() * wn.sum()
    return num / den if den > 0 else float("nan")


def metrics(conf, cor, w):
    a = aurc(conf, cor, w)
    a_star = aurc(cor.astype(float), cor, w)          # correct answers first: the optimum
    return {"aurc": a, "e_aurc": a - a_star, "auroc": auroc(conf, cor, w)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_c", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--systems", nargs="+", default=None, help="subset of SYSTEMS (M0 and M1 always kept)")
    a = ap.parse_args()
    sc = json.load(open(a.stage_c))
    rng = np.random.default_rng(0)
    res = {"note": "test images, frozen ts_local T; e_aurc = aurc - aurc*; auroc: correct vs wrong by max p",
           "systems": {}, "contrast_M1_M0": {}}
    items = {}
    chosen = {k: v for k, v in SYSTEMS.items() if a.systems is None or k in a.systems or k in ("M0", "M1")}
    for sname, ckpts in chosen.items():
        res["systems"][sname] = {}
        for stem in STEMS:
            vals = []
            for c in ckpts:
                key = "choice_logits" if c.startswith("b2") else "lm_option_logits"
                d = load(paths.PREDS, c, stem, key)
                if d is None:
                    break
                T = sc["per_ckpt"][c]["ts_local"][stem]["temperature"]
                p = M.softmax(d["logits"], T, d["mask"])
                t = ~d["calib"]
                conf, cor = p[t].max(1), (p[t].argmax(1) == d["label"][t]).astype(float)
                parents = [x for x, cc in zip(d["parent"], d["calib"]) if not cc]
                items[(sname, c, stem)] = (conf, cor, parents)
                vals.append(metrics(conf, cor, np.ones(len(cor))))
            if len(vals) == len(ckpts):
                res["systems"][sname][stem] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
        got = [s for s in STEMS if s in res["systems"][sname]]
        if len(got) == len(STEMS):
            res["systems"][sname]["macro"] = {k: float(np.mean([res["systems"][sname][s][k] for s in STEMS]))
                                              for k in ("aurc", "e_aurc", "auroc")}
        print("scored", sname, flush=True)

    # paired bootstrap, M1 (seed mean) - M0, same image resample per benchmark
    boots = {k: np.zeros(a.n_boot) for k in ("aurc", "e_aurc", "auroc")}
    for stem in STEMS:
        _, _, parents = items[("M0", "B1_k", stem)]
        uniq = sorted(set(parents)); pos = {p: i for i, p in enumerate(uniq)}
        cid = np.array([pos[p] for p in parents])
        for b in range(a.n_boot):
            w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[cid].astype(float)
            m0 = metrics(*items[("M0", "B1_k", stem)][:2], w)
            m1s = [metrics(*items[("M1", c, stem)][:2], w) for c in SYSTEMS["M1"]]
            for k in boots:
                boots[k][b] += (np.mean([m[k] for m in m1s]) - m0[k]) / len(STEMS)
        for k in ("aurc", "e_aurc", "auroc"):
            pt = res["systems"]["M1"][stem][k] - res["systems"]["M0"][stem][k]
            res["contrast_M1_M0"].setdefault(stem, {})[k] = pt
    for k, v in boots.items():
        pt = res["systems"]["M1"]["macro"][k] - res["systems"]["M0"]["macro"][k]
        res["contrast_M1_M0"].setdefault("macro", {})[k] = {"mean": pt, "ci": [float(np.quantile(v, .025)),
                                                                             float(np.quantile(v, .975))]}
    json.dump(res, open(a.out, "w"), indent=1)
    for s, r in res["systems"].items():
        if "macro" in r:
            print(f"{s:<9} " + "  ".join(f"{k} {r['macro'][k]:.3f}" for k in ("aurc", "e_aurc", "auroc"))
                  + "   | " + " ".join(f"{st[:5]}:{r[st]['auroc']:.3f}" for st in STEMS))
    print("M1-M0 macro:", json.dumps(res["contrast_M1_M0"]["macro"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

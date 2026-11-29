"""Calibration study (paper Sec. 5): does answer SFT make the probabilities trustworthy?

Four systems, no new training, scored from the raw candidate logits already on
disk:

    M0  original 4B Instruct            raw candidate distribution
    M1  answer SFT, three seeds         raw
    M2  original 4B Instruct            temperature scaling (TS)
    M3  answer SFT, three seeds         TS, one temperature per checkpoint

plus the controls the study allows when a matched checkpoint already exists
(a2k answer SFT and the b2k typed head on the same varied-K corpus; the 8B
pair for scale).  Nothing here retrains or re-runs a model.

Splits.  Each benchmark's prediction file is split by parent image with the
same deterministic `calib_mask` every earlier table used, so the locked test
portion is unchanged.  Temperatures and risk thresholds are fitted on the
calibration portion only and frozen before the test portion is read.

Two TS protocols:
    ts_local     T fitted on that benchmark's own calibration images
    ts_transfer  T fitted on the pooled calibration images of the two tasks
                 post-training saw (GQA, SNLI-VE), frozen onto all four

Uncertainty.  Image-cluster bootstrap on the test portion.  For a multi-seed
system the same image resample is scored for every seed and the seeds are
averaged, so the interval covers the image sample, not seed variance; seed
spread is reported separately as a standard deviation.  Paired contrasts use
the same resample on both sides.  Benchmarks are resampled independently
(their images are disjoint) and the macro is the mean over the four.

    python vdm/eval/calibration_study.py --out $VDM_ROOT/reports/stage_c.json
"""
from __future__ import annotations

import argparse, json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm import paths
from vdm.eval import metrics as M
from vdm.eval.benchmarks import BENCHMARKS
from vdm.eval.report import calib_mask, load_pred

# name -> (prediction dirs, one per seed; readout key)
SYSTEMS = {
    "M0":     (["B1_k"], "lm_option_logits"),
    "M1":     (["a2_s0", "a2_s1", "a2_s2"], "lm_option_logits"),
    "A2k":    (["a2k_s0", "a2k_s1", "a2k_s2"], "lm_option_logits"),
    "H2k":    (["b2k_s0", "b2k_s1", "b2k_s2"], "choice_logits"),
    "M0_8b":  (["B1_8b"], "lm_option_logits"),
    "M1_8b":  (["a2_8b_s0", "a2_8b_s1", "a2_8b_s2"], "lm_option_logits"),
    # stage D2: continuations of a2_s{0,1,2}, identical budget, objective varies
    "D_full": ([f"d2_c_full_s{i}" for i in range(3)], "lm_option_logits"),
    "D_ce":   ([f"d2_c_ce_s{i}" for i in range(3)], "lm_option_logits"),
    "D_brier": ([f"d2_c_brier_s{i}" for i in range(3)], "lm_option_logits"),
    "D_ceperm": ([f"d2_c_ce_perm_s{i}" for i in range(3)], "lm_option_logits"),
    # S4: vLLM /v1/systemone with its native template; log p stored as logits
    "S4_M0":  (["S4_B1_k"], "lm_option_logits"),
    "S4_M1":  (["S4_a2_s0"], "lm_option_logits"),
    # commercial decision APIs (vdm/bench/api_to_preds.py): log of the returned,
    # 2-decimal probabilities floored at 0.005; _f4 floors at 1e-4 instead
    "API_luna":    (["API_luna"], "lm_option_logits"),
    "API_jev":     (["API_jev"], "lm_option_logits"),
    "API_luna_f4": (["API_luna_f4"], "lm_option_logits"),
    "API_jev_f4":  (["API_jev_f4"], "lm_option_logits"),
}
PROTOCOLS = ["raw", "ts_local", "ts_transfer"]
SEEN = [stem for _, stem, seen in BENCHMARKS if seen]
RISK_TARGETS = [0.05, 0.10]
ERR_CONF = [0.9, 0.95]

# (label, system, protocol) pairs fixed in advance as the main contrasts
CONTRASTS = [
    ("M1-M0", ("M1", "raw"), ("M0", "raw")),
    ("M2-M0", ("M0", "ts_local"), ("M0", "raw")),
    ("M3-M1", ("M1", "ts_local"), ("M1", "raw")),
    ("M3-M2", ("M1", "ts_local"), ("M0", "ts_local")),
    ("H2k-A2k (raw)", ("H2k", "raw"), ("A2k", "raw")),
    ("H2k-A2k (ts)", ("H2k", "ts_local"), ("A2k", "ts_local")),
    # D2, all after TS: against the released model and against more training
    ("Dfull-M3", ("D_full", "ts_local"), ("M1", "ts_local")),
    ("Dce-Dfull", ("D_ce", "ts_local"), ("D_full", "ts_local")),
    ("Dbrier-Dfull", ("D_brier", "ts_local"), ("D_full", "ts_local")),
    ("Dceperm-Dfull", ("D_ceperm", "ts_local"), ("D_full", "ts_local")),
    ("Dbrier-Dce", ("D_brier", "ts_local"), ("D_ce", "ts_local")),
    ("Dceperm-Dce", ("D_ceperm", "ts_local"), ("D_ce", "ts_local")),
    # native endpoint vs our readout on the same weights (seed 0 only on the S4 side)
    ("S4_M0-M0 (raw)", ("S4_M0", "raw"), ("M0", "raw")),
    ("S4_M1-M1 (raw)", ("S4_M1", "raw"), ("M1", "raw")),
    ("S4_M1-M3 (ts)", ("S4_M1", "ts_local"), ("M1", "ts_local")),
    # decision APIs against the released model, each with its own task-local TS
    ("Luna-M1 (raw)", ("API_luna", "raw"), ("M1", "raw")),
    ("Jev-M1 (raw)", ("API_jev", "raw"), ("M1", "raw")),
    ("Luna-M3 (ts)", ("API_luna", "ts_local"), ("M1", "ts_local")),
    ("Jev-M3 (ts)", ("API_jev", "ts_local"), ("M1", "ts_local")),
    ("Jev-Luna (ts)", ("API_jev", "ts_local"), ("API_luna", "ts_local")),
]
BOOT_METRICS = ["accuracy", "nll", "brier", "ece15", "aurc_maxp"]


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load(preds_root: str, sub: str, stem: str, key: str) -> dict | None:
    """Original (un-intervened) items of one benchmark, sorted by item id so
    every system lines up row for row."""
    f = os.path.join(preds_root, sub, f"{stem}.jsonl")
    if not os.path.exists(f):
        return None
    d = load_pred(f, key)
    if d is None:
        return None
    keep = [i for i, iv in enumerate(d["intervention"]) if iv == "none"]
    keep.sort(key=lambda i: d["item_id"][i])
    keep = np.array(keep)
    out = {
        "logits": d["logits"][keep], "mask": d["mask"][keep], "label": d["label"][keep],
        "n_options": d["n_options"][keep],
        "parent": [d["parent"][i] for i in keep], "item_id": [d["item_id"][i] for i in keep],
    }
    out["calib"] = calib_mask(out["parent"])
    return out


def fit_t(logits, mask, labels) -> float:
    """TS on the valid candidates only.  Padded slots hold -1e4 already, but the
    mask is applied anyway so a small T cannot let padding leak probability."""
    z = np.where(mask, logits, -1e4)
    return M.fit_temperature(z, labels)


# --------------------------------------------------------------------------- #
# weighted metrics: one row of `w` per bootstrap resample, w=1 is the point
# --------------------------------------------------------------------------- #
def per_item(p: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    n = len(y)
    py = np.clip(p[np.arange(n), y], 1e-12, 1.0)
    onehot = np.zeros_like(p); onehot[np.arange(n), y] = 1.0
    conf = p.max(1)
    srt = np.sort(np.where(mask, p, -1.0), axis=1)
    ent = -np.sum(np.where(p > 0, p * np.log(np.clip(p, 1e-12, 1)), 0.0), axis=1)
    return {
        "correct": (p.argmax(1) == y).astype(float),
        "nll": -np.log(py),
        "brier": np.sum((p - onehot) ** 2, axis=1),     # summed over classes, not / K
        "conf": conf,
        "margin": srt[:, -1] - srt[:, -2],
        "negent": -ent,
    }


def w_ece(conf, correct, W, n_bins=15, equal_mass=False):
    if equal_mass:
        edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
        b = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    else:
        b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    B = np.zeros((len(conf), n_bins)); B[np.arange(len(conf)), b] = 1.0
    gap = np.abs(W @ (B * correct[:, None]) - W @ (B * conf[:, None]))
    return gap.sum(1) / W.sum(1)


def w_aurc(score, correct, W):
    order = np.argsort(-score, kind="mergesort")
    Wo, c = W[:, order], correct[order]
    cw = np.cumsum(Wo, 1)
    risk = 1.0 - np.cumsum(Wo * c, 1) / np.clip(cw, 1e-12, None)
    # step integral over coverage: each accepted item adds its risk times its mass
    return np.sum(risk * (Wo / cw[:, -1:]), 1)


def w_metrics(it: dict, W: np.ndarray) -> dict[str, np.ndarray]:
    tot = W.sum(1)
    mean = lambda v: (W @ v) / tot
    return {
        "accuracy": mean(it["correct"]), "nll": mean(it["nll"]), "brier": mean(it["brier"]),
        "ece15": w_ece(it["conf"], it["correct"], W),
        "aurc_maxp": w_aurc(it["conf"], it["correct"], W),
    }


def point_metrics(it: dict, p: np.ndarray, y: np.ndarray, n_opt: np.ndarray) -> dict:
    one = np.ones((1, len(y)))
    r = {k: float(v[0]) for k, v in w_metrics(it, one).items()}
    r.update({
        "ece10": float(w_ece(it["conf"], it["correct"], one, 10)[0]),
        "ece20": float(w_ece(it["conf"], it["correct"], one, 20)[0]),
        "ece15_eqmass": float(w_ece(it["conf"], it["correct"], one, 15, True)[0]),
        "aurc_margin": float(w_aurc(it["margin"], it["correct"], one)[0]),
        "aurc_negent": float(w_aurc(it["negent"], it["correct"], one)[0]),
        "conf_minus_acc": float(it["conf"].mean() - it["correct"].mean()),
        "n": int(len(y)),
    })
    err = it["correct"] == 0
    for c in ERR_CONF:
        r[f"err_conf_ge_{c}"] = float(np.mean(it["conf"][err] >= c)) if err.any() else float("nan")
    r["by_k"] = {}
    for k in sorted(set(n_opt.tolist())):
        m = n_opt == k
        r["by_k"][int(k)] = {"n": int(m.sum()),
                             "accuracy": float(it["correct"][m].mean()),
                             "nll": float(it["nll"][m].mean()),
                             "conf_minus_acc": float(it["conf"][m].mean() - it["correct"][m].mean())}
    return r


def reliability(conf, correct, n_bins=15):
    b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    return [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "n": int((b == i).sum()),
             "conf": float(conf[b == i].mean()) if (b == i).any() else None,
             "acc": float(correct[b == i].mean()) if (b == i).any() else None}
            for i in range(n_bins)]


def selective(cal_it, test_it, test_parent, W):
    """Threshold on calibration max p, frozen, then read on test."""
    out = {}
    for tr in RISK_TARGETS:
        thr = M.threshold_for_risk(cal_it["conf"], cal_it["correct"], tr)
        feasible = bool(np.any(cal_it["conf"] >= thr))
        acc = (test_it["conf"] >= thr).astype(float)
        wa = W @ acc
        cov = wa / W.sum(1)
        risk = 1.0 - (W @ (acc * test_it["correct"])) / np.clip(wa, 1e-12, None)
        risk = np.where(wa > 0, risk, np.nan)
        out[str(tr)] = {
            "threshold": thr, "feasible_on_calib": feasible,
            "coverage": cov, "risk": risk,
            "n_accept": int(acc.sum()),
            "n_images_accept": len({test_parent[i] for i in np.where(acc > 0)[0]}),
        }
    return out


# --------------------------------------------------------------------------- #
def summarise(arrs: list[np.ndarray]) -> dict:
    """Seeds -> mean of the per-resample statistic; [0] is the point."""
    a = np.nanmean(np.stack(arrs), 0)
    boot = a[1:]
    boot = boot[np.isfinite(boot)]
    lo, hi = (np.quantile(boot, [0.025, 0.975]) if len(boot) else (np.nan, np.nan))
    return {"mean": float(a[0]), "ci": [float(lo), float(hi)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_root", default=paths.PREDS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stems", nargs="+", default=None,
                    help="benchmark files to score, e.g. swap tallyqa for tallyqa_l; seen tasks "
                         "(for ts_transfer) stay GQA and SNLI-VE")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    stems = a.stems or [s for _, s, _ in BENCHMARKS]

    # ------------------------------------------------------------- load all
    data = {}       # (system, ckpt, stem) -> dict
    for sname, (subs, key) in SYSTEMS.items():
        for sub in subs:
            for stem in stems:
                d = load(a.preds_root, sub, stem, key)
                if d is not None:
                    data[(sname, sub, stem)] = d
    # every system must line up with M0 on every benchmark, or the paired
    # bootstrap compares different questions
    # a checkpoint still being scored can have a short file; drop it whole
    bad = {sub for (s, sub, stem), d in data.items()
           if d["item_id"] != data[("M0", "B1_k", stem)]["item_id"]}
    for sub in sorted(bad):
        print(f"skip {sub}: does not align with M0 (incomplete?)", flush=True)
    data = {k: v for k, v in data.items() if k[1] not in bad}

    # one set of cluster weights per benchmark, shared by every system
    W = {}
    for stem in stems:
        ref = data[("M0", "B1_k", stem)]
        tp = [p for p, c in zip(ref["parent"], ref["calib"]) if not c]
        uniq = sorted(set(tp)); pos = {p: i for i, p in enumerate(uniq)}
        cid = np.array([pos[p] for p in tp])
        draws = rng.integers(0, len(uniq), size=(a.n_boot, len(uniq)))
        cw = np.stack([np.bincount(r, minlength=len(uniq)) for r in draws]).astype(float)
        W[stem] = np.vstack([np.ones(len(tp)), cw[:, cid]])

    # ------------------------------------------------------------- score
    res = {"protocol": {"split": "calib_mask(frac=0.3, salt=vdm-calib) by parent image",
                        "items": "intervention == none", "n_boot": a.n_boot,
                        "ts_transfer_fit_on": SEEN, "risk_targets": RISK_TARGETS,
                        "systems": {k: {"ckpts": v[0], "readout": v[1]} for k, v in SYSTEMS.items()}},
           "temperatures": {}, "per_ckpt": {}, "systems": {}, "contrasts": {}}
    boot = {}       # (system, protocol, stem, metric) -> list over ckpts of (B+1,) arrays

    for sname, (subs, _) in SYSTEMS.items():
        for sub in subs:
            if not all((sname, sub, s) in data for s in stems):
                print(f"skip {sub}: not every benchmark is on disk", flush=True)
                continue
            # temperatures, calibration images only
            T = {"raw": {s: 1.0 for s in stems}, "ts_local": {}, "ts_transfer": {}}
            for s in stems:
                d = data[(sname, sub, s)]; c = d["calib"]
                T["ts_local"][s] = fit_t(d["logits"][c], d["mask"][c], d["label"][c])
            pooled = [data[(sname, sub, s)] for s in SEEN]
            Kmax = max(d["logits"].shape[1] for d in pooled)
            pad = lambda x, v: np.pad(x, ((0, 0), (0, Kmax - x.shape[1])), constant_values=v)
            Tt = fit_t(np.vstack([pad(d["logits"][d["calib"]], -1e4) for d in pooled]),
                       np.vstack([pad(d["mask"][d["calib"]], False) for d in pooled]),
                       np.concatenate([d["label"][d["calib"]] for d in pooled]))
            T["ts_transfer"] = {s: Tt for s in stems}
            res["temperatures"][sub] = {"ts_local": T["ts_local"], "ts_transfer": Tt}

            for proto in PROTOCOLS:
                for s in stems:
                    d = data[(sname, sub, s)]; c = d["calib"]
                    p = M.softmax(d["logits"], T[proto][s], d["mask"])
                    it_all = per_item(p, d["label"], d["mask"])
                    tst = {k: v[~c] for k, v in it_all.items()}
                    cal = {k: v[c] for k, v in it_all.items()}
                    pt = point_metrics(tst, p[~c], d["label"][~c], d["n_options"][~c])
                    pt["temperature"] = T[proto][s]
                    pt["reliability"] = reliability(tst["conf"], tst["correct"])
                    tparent = [x for x, cc in zip(d["parent"], c) if not cc]
                    sel = selective(cal, tst, tparent, W[s])
                    pt["selective"] = {tr: {"threshold": v["threshold"],
                                            "feasible_on_calib": v["feasible_on_calib"],
                                            "coverage": float(v["coverage"][0]),
                                            "risk": float(v["risk"][0]),
                                            "n_accept": v["n_accept"],
                                            "n_images_accept": v["n_images_accept"]}
                                       for tr, v in sel.items()}
                    res["per_ckpt"].setdefault(sub, {}).setdefault(proto, {})[s] = pt
                    wm = w_metrics(tst, W[s])
                    for m in BOOT_METRICS:
                        boot.setdefault((sname, proto, s, m), []).append(wm[m])
                    for tr, v in sel.items():
                        boot.setdefault((sname, proto, s, f"cov@{tr}"), []).append(v["coverage"])
                        boot.setdefault((sname, proto, s, f"risk@{tr}"), []).append(v["risk"])
            print(f"scored {sname}/{sub}", flush=True)

    # ------------------------------------------------------------- aggregate
    allm = BOOT_METRICS + [f"{q}@{tr}" for tr in RISK_TARGETS for q in ("cov", "risk")]

    def sys_arr(sname, proto, s, m):
        return np.nanmean(np.stack(boot[(sname, proto, s, m)]), 0)

    for sname, (subs, _) in SYSTEMS.items():
        done = [sub for sub in subs if sub in res["per_ckpt"]]
        if not done:
            continue
        for proto in PROTOCOLS:
            row = {}
            for s in stems:
                row[s] = {m: summarise(boot[(sname, proto, s, m)]) for m in allm}
                for m in BOOT_METRICS:
                    vals = [res["per_ckpt"][sub][proto][s][m] for sub in done]
                    row[s][m]["seed_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            row["macro"] = {m: summarise([np.mean([sys_arr(sname, proto, s, m) for s in stems], 0)])
                            for m in BOOT_METRICS}
            row["n_ckpts"] = len(done)
            res["systems"].setdefault(sname, {})[proto] = row

    for label, (sa, pa), (sb, pb) in CONTRASTS:
        if sa not in res["systems"] or sb not in res["systems"]:
            continue
        row = {}
        for s in stems + ["macro"]:
            row[s] = {}
            for m in BOOT_METRICS:
                if s == "macro":
                    da = np.mean([sys_arr(sa, pa, x, m) for x in stems], 0)
                    db = np.mean([sys_arr(sb, pb, x, m) for x in stems], 0)
                else:
                    da, db = sys_arr(sa, pa, s, m), sys_arr(sb, pb, s, m)
                row[s][m] = summarise([da - db])
        res["contrasts"][label] = row

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)

    # ------------------------------------------------------------- print
    f = lambda x: f"{x['mean']:.3f}[{x['ci'][0]:.3f},{x['ci'][1]:.3f}]"
    print(f"\n{'system':<8}{'proto':<12}" + "".join(f"{m:>26}" for m in BOOT_METRICS))
    for sname, rows in res["systems"].items():
        for proto, row in rows.items():
            print(f"{sname:<8}{proto:<12}" + "".join(f"{f(row['macro'][m]):>26}" for m in BOOT_METRICS))
    print("\ncontrasts (macro)")
    for label, row in res["contrasts"].items():
        print(f"{label:<16}" + "".join(f"{f(row['macro'][m]):>26}" for m in BOOT_METRICS))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()

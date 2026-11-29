"""The reliability and risk-coverage figures of the paper, from stage_c.json and the raw predictions.

Fig 1  reliability: confidence vs accuracy on the locked test images, before
       (top row) and after task-local TS (bottom row), M0 against M1.  M1's
       bins pool its three seeds weighted by count; bins with < 20 questions
       are dropped as too noisy to plot.
Fig 2  risk-coverage after TS: the descriptive curve on test, and the frozen
       deployment points -- thresholds chosen on calibration for 5% / 10%
       risk, then read on test.  A point above its dashed target line missed.

M1 is slot-1 blue with squares and solid lines, M0 slot-2 orange with circles
and dashed lines, so the pair stays apart without colour.

    python reports/v3_figures.py --stage_c $VDM_ROOT/reports/v3/stage_c.json --out_dir .
"""
from __future__ import annotations

import argparse, json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vdm import paths
from vdm.eval import metrics as M
from vdm.eval.calibration_study import load

BENCH = [("gqa_val", "GQA-Choice"), ("snli_ve", "SNLI-VE"),
         ("textvqa_k8", "TextVQA-Choice†"), ("tallyqa", "TallyQA-Choice†")]
TALLY_TITLE = {"tallyqa": "TallyQA-Choice† (short)", "tallyqa_l": "TallyQA-Choice†"}
SYS = {"M0": {"ckpts": ["B1_k"], "label": "Original 4B (M0)", "color": "#eb6834", "marker": "o", "ls": "--"},
       "M1": {"ckpts": ["a2_s0", "a2_s1", "a2_s2"], "label": "Answer SFT (M1)", "color": "#2a78d6",
              "marker": "s", "ls": "-"}}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MIN_BIN = 20


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=8.5, width=0.6)


def pooled_bins(sc, ckpts, proto, stem):
    acc = {}
    for c in ckpts:
        for b in sc["per_ckpt"][c][proto][stem]["reliability"]:
            if b["n"]:
                a = acc.setdefault(b["lo"], [0, 0.0, 0.0])
                a[0] += b["n"]; a[1] += b["n"] * b["conf"]; a[2] += b["n"] * b["acc"]
    out = [(v[1] / v[0], v[2] / v[0], v[0] / len(ckpts)) for k, v in sorted(acc.items()) if v[0] / len(ckpts) >= MIN_BIN]
    return np.array(out) if out else np.zeros((0, 3))


def fig_reliability(sc, out):
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True, sharey=True)
    for r, proto in enumerate(["raw", "ts_local"]):
        for c, (stem, title) in enumerate(BENCH):
            ax = axes[r, c]; style(ax)
            ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=":")
            for s in SYS.values():
                b = pooled_bins(sc, s["ckpts"], proto, stem)
                if len(b):
                    ax.plot(b[:, 0], b[:, 1], color=s["color"], ls=s["ls"], lw=1.5,
                            marker=s["marker"], ms=3.5, mec="#fcfcfb", mew=0.8, label=s["label"])
            ece = {k: sc["systems"][k][proto][stem]["ece15"]["mean"] for k in SYS}
            ax.text(0.03, 0.97, f"ECE M0 {ece['M0']:.3f}\nECE M1 {ece['M1']:.3f}",
                    transform=ax.transAxes, va="top", fontsize=7.5, color=MUTED, family="monospace")
            if r == 0:
                ax.set_title(title, fontsize=9.5, color=INK)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        axes[r, 0].set_ylabel(("Raw" if proto == "raw" else "After TS") + "\naccuracy", fontsize=8.5, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("confidence (max p)", fontsize=8.5, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out); fig.savefig(out[:-4] + ".png", dpi=200); plt.close(fig)
    print("wrote", out)


def test_conf(sc, ckpt, key, stem):
    d = load(paths.PREDS, ckpt, stem, key)
    T = sc["per_ckpt"][ckpt]["ts_local"][stem]["temperature"]
    p = M.softmax(d["logits"], T, d["mask"])
    t = ~d["calib"]
    return p[t].max(1), (p[t].argmax(1) == d["label"][t]).astype(float)


def fig_risk_coverage(sc, out):
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.1))
    for c, (stem, title) in enumerate(BENCH):
        ax = axes[c]; style(ax)
        for s in SYS.values():
            # one seed's curve keeps the line honest; the points average the seeds
            conf, cor = test_conf(sc, s["ckpts"][0], "lm_option_logits", stem)
            cov, risk = M.risk_coverage(conf, cor)
            cov, risk = cov[MIN_BIN:], risk[MIN_BIN:]       # the first few accepts are noise
            ax.plot(cov, risk, color=s["color"], ls=s["ls"], lw=1.5, label=s["label"])
            for tr, mk in (("0.05", "v"), ("0.1", "^")):
                pts = [sc["per_ckpt"][k]["ts_local"][stem]["selective"][tr] for k in s["ckpts"]]
                ax.plot(np.mean([p["coverage"] for p in pts]), np.nanmean([p["risk"] for p in pts]),
                        marker=mk, ms=6, color=s["color"], mec="#fcfcfb", mew=1.0, ls="none")
        for tr in (0.05, 0.10):
            ax.axhline(tr, color=MUTED, lw=0.7, ls="--")
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xlim(0, 1.02); ax.set_ylim(0, max(0.15, ax.get_ylim()[1]))
        ax.set_xlabel("coverage", fontsize=8.5, color=INK)
    axes[0].set_ylabel("risk (error among accepted)", fontsize=8.5, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="v", ls="none", color=MUTED, ms=5),
          plt.Line2D([], [], marker="^", ls="none", color=MUTED, ms=5)]
    l += ["frozen 5% threshold", "frozen 10% threshold"]
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out); fig.savefig(out[:-4] + ".png", dpi=200); plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage_c", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tally", default="tallyqa", choices=list(TALLY_TITLE),
                    help="which TallyQA build the fourth panel shows")
    a = ap.parse_args()
    BENCH[3] = (a.tally, TALLY_TITLE[a.tally])
    sc = json.load(open(a.stage_c))
    os.makedirs(a.out_dir, exist_ok=True)
    fig_reliability(sc, os.path.join(a.out_dir, "v3_fig1_reliability.pdf"))
    fig_risk_coverage(sc, os.path.join(a.out_dir, "v3_fig2_risk_coverage.pdf"))


if __name__ == "__main__":
    main()

"""Generate the project page from result files and checked-in paper figures.

Every number on the page that the paper also reports comes from the paper's
own macros: the build runs code/reports/make_tables_v3.py on data/v3 and the
template names each value as `{{vj:key}}` (or `{{pct:a/b}}` for a bar width).
A key the paper does not define stops the build, so the page cannot drift from
the paper. The hosted-API comparison comes from data/api_comparison.json and
the demo from data/demos.json.
"""
from __future__ import annotations

import argparse, json, os, re, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def paper_macros(v3: str) -> dict[str, str]:
    """Run the paper's table build on `v3` and return its named numbers."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, os.path.join(REPO, "code", "reports", "make_tables_v3.py"),
                        "--results", v3, "--out_dir", tmp], check=True, stdout=subprocess.DEVNULL)
        tex = open(os.path.join(tmp, "macros_v3.tex")).read()
    vals = {}
    for key, val in re.findall(r"\\@namedef\{VJ@(.+?)\}\{(.*)\}\s*$", tex, flags=re.M):
        vals[key] = val.replace(r"\%", "%").replace("{,}", ",").replace(r"\,", " ")
    return vals


def fill(html: str, vj: dict[str, str]) -> str:
    missing = []

    def value(key):
        if key not in vj:
            missing.append(key)
            return ""
        return vj[key]

    def number(key):
        return float(value(key).replace(",", "").rstrip("%") or "nan")

    html = re.sub(r"\{\{vj:([^}]+)\}\}", lambda m: value(m.group(1)), html)
    html = re.sub(r"\{\{pct:([^/}]+)/([^}]+)\}\}",
                  lambda m: f"{100 * number(m.group(1)) / number(m.group(2)):.1f}%", html)
    if missing:
        raise SystemExit(f"the paper defines no number for: {sorted(set(missing))}")
    return html


def build(reports: str, v3: str, template: str, out: str, demos: str | None = None) -> None:
    vj = paper_macros(v3)

    # the execution-path explorer: one group at a time, per path and N
    srv = {n: {p: {m: float(vj[f"srv.{p}.cold.{n}.{m}"].replace(",", ""))
                   for m in ("msq", "kv", "p95")}
               for p in ("S0", "S1", "S2", "S3")}
           for n in ("1", "8", "32")}

    demo_blob = "{}"
    if demos and os.path.exists(demos):
        demo_blob = json.dumps(json.load(open(demos)), separators=(",", ":"))

    # hosted decision APIs on the same test questions (data/api_comparison.json)
    api = json.load(open(os.path.join(reports, "api_comparison.json")))
    cols = ["gqa_val", "snli_ve", "textvqa_k8", "tallyqa_l", "macro"]
    best = {c: max(s["accuracy"][c] for s in api["systems"]) for c in cols}
    best.update(nll_ts=min(s["nll_ts"] for s in api["systems"]), ece_ts=min(s["ece_ts"] for s in api["systems"]),
                auroc=max(s["auroc"] for s in api["systems"]))

    def cell(v, k):
        text = f"{v:.3f}"
        return f'<td class="mono">{f"<strong>{text}</strong>" if v == best[k] else text}</td>'

    def failed(s):
        return f'<td class="mono">{100 * s["failed"]:.1f}%</td>' if "failed" in s else '<td class="mono">&ndash;</td>'

    api_rows = "".join(
        f'<tr><td>{s["name"]}</td>' + "".join(cell(s["accuracy"][c], c) for c in cols)
        + cell(s["nll_ts"], "nll_ts") + cell(s["ece_ts"], "ece_ts") + cell(s["auroc"], "auroc")
        + failed(s) + "</tr>"
        for s in api["systems"])
    by = {s["key"]: s for s in api["systems"]}

    subs = {
        "__API_ROWS__": api_rows,
        "__COMPARISON_DATA__": json.dumps(api["systems"]),
        "__BENCHMARK_BARS__": "".join(
            f'<div class="brow"><div class="blabel"><span>{s["name"]}</span><strong>{100*s["accuracy"]["macro"]:.1f}%</strong></div><div class="btrack"><i style="width:{100*s["accuracy"]["macro"]}%"></i></div></div>'
            for s in api["systems"] if s["key"] in ("M1", "API_jev", "API_luna")),
        "__API_4B_PCT__": f'{100 * by["M1"]["accuracy"]["macro"]:.1f}',
        "__API_GAIN_JEV__": f'{api["headline_comparison"]["gains_pp"]["API_jev"]:.2f}',
        "__API_GAIN_OPENAI__": f'{api["headline_comparison"]["gains_pp"]["API_luna"]:.2f}',
        "__API_PROTOCOL__": api["protocol"],
        "__DEMOS__": demo_blob,
        "__SRV__": json.dumps(srv, separators=(",", ":")),
    }
    html = open(template).read()
    for k, v in subs.items():
        html = html.replace(k, v)
    left = sorted(set(re.findall(r"__[A-Z0-9_]+__", html)))
    if left:
        raise SystemExit(f"unsubstituted tokens remain: {left}")
    html = fill(html, vj)
    out_dir = os.path.dirname(out) or "."
    os.makedirs(out_dir, exist_ok=True)
    open(out, "w").write(html)
    figures = os.path.join(REPO, "assets", "figures")
    for asset in ("multi_question_inference.gif", "multi_question_inference.png", "architecture.png",
                  "serving.png", "api_comparison.svg", "api_comparison.png", "api_comparison_mobile.svg"):
        shutil.copy2(os.path.join(figures, asset), os.path.join(out_dir, asset))
    for fig in ("v3_fig1_reliability.png", "v3_fig2_risk_coverage.png"):
        shutil.copy2(os.path.join(v3, "figures_tl", fig), os.path.join(out_dir, fig))
    shutil.copytree(os.path.join(REPO, "assets", "brand"), os.path.join(out_dir, "brand"), dirs_exist_ok=True)
    print(f"wrote {out} ({len(html)} bytes, {len(vj)} paper numbers available)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default=os.path.join(REPO, "data"),
                    help="directory holding api_comparison.json")
    ap.add_argument("--v3", default=os.path.join(REPO, "data", "v3"),
                    help="the scored results behind the current paper version")
    ap.add_argument("--template", default=os.path.join(HERE, "template.html"))
    # docs/ is what GitHub Pages serves with no further configuration
    ap.add_argument("--out", default=os.path.join(REPO, "docs", "index.html"))
    ap.add_argument("--demos", default=os.path.join(REPO, "data", "demos.json"),
                    help="real predictions and images for the demo section")
    a = ap.parse_args()
    build(a.reports, a.v3, a.template, a.out, a.demos)

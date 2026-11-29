"""Commercial decision APIs on the same questions as every other system.

Two providers, each pinned to a dated model so a rerun hits the same weights:

    openrouter  OpenAI GPT-6 Luna Decisions through OpenRouter's Decisions API
                (POST /api/alpha/decisions, model openai/gpt-6-luna-decisions-20261006)
    typesafe    TypeSafe Jev through TypeSafe's own System One API
                (POST /v1/systemone, model jev-1.14.0, images enabled by header)

Both receive the same request content: one request per image carrying all of
that image's questions, the state "Answer from the attached image." followed by
the image, each question's text as its instructions, and its options, in their
displayed order, as the choice criteria with no descriptions.  SNLI-VE Claim
items use the three claim options as choices.

Each returned option probability is written in the prediction-file schema,
`lm_option_logits` = log max(p, FLOOR) in candidate order, so the calibration study scores the
APIs with the same split, TS and bootstrap as our own systems.  The APIs round
probabilities (often to 0 or 1), so FLOOR bounds the NLL of a confident miss and
is recorded in every row; the raw responses are kept for audit.  Requests that
fail or come back refused are written as rows with an "error" and never
silently dropped.

API keys are read from a .env file at the repository root (never committed) (open_router_key, type_safe_key)
and never printed.

    python vdm/bench/decision_api_eval.py --provider typesafe --items work/v3eval/gqa_val.jsonl \
        --image_root <local copy> --out preds/API_jev/gqa_val.jsonl --limit_questions 50
"""
from __future__ import annotations

import argparse, base64, collections, json, math, os, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from vdm.models.prompts import CLAIM_OPTIONS

PROVIDERS = {
    "openrouter": {"url": "https://openrouter.ai/api/alpha/decisions",
                   "model": "openai/gpt-6-luna-decisions-20261006", "key": "open_router_key"},
    "typesafe":   {"url": "https://api.typesafe.ai/v1/systemone",
                   "model": "jev-1.14.0", "key": "type_safe_key"},
}
STATE_TEXT = "Answer from the attached image."
FLOOR = 1e-4
KEEP = ["item_id", "base_id", "parent_image_id", "source", "task_family", "qtype",
        "intervention", "label", "answerable"]


def load_env(path):
    env = {}
    for line in open(path):
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def options_of(it):
    return list(CLAIM_OPTIONS) if it["qtype"] == "claim" and not it.get("candidates") else list(it["candidates"])


def build_request(provider, model, img_bytes, fmt, its):
    questions = {f"q{i}": {"type": "choice", "instructions": it["instruction"],
                           "criteria": {o: None for o in options_of(it)}} for i, it in enumerate(its)}
    if provider == "openrouter":
        url = f"data:image/{'jpeg' if fmt == 'jpg' else fmt};base64," + base64.b64encode(img_bytes).decode()
        return {"model": model, "state": [STATE_TEXT, {"type": "image_url", "image_url": {"url": url}}],
                "questions": questions}, {}
    ref = "img-" + uuid.uuid4().hex
    return {"model": model, "state": [STATE_TEXT, ref],
            "assets": {ref: {"type": "image", "format": fmt, "data_base64": base64.b64encode(img_bytes).decode()}},
            "questions": questions}, {"TypeSafe-Danger-Zone-Images": "true"}


def post(url, key, body, extra_headers, retries=5):
    import urllib.request, urllib.error
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json", **extra_headers}
    data = json.dumps(body).encode()
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=180)
            return r.status, json.load(r), time.perf_counter() - t0
        except urllib.error.HTTPError as e:
            msg = e.read()[:800].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            return e.code, msg, time.perf_counter() - t0
        except Exception as e:                       # timeouts, resets
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            return -1, repr(e), time.perf_counter() - t0


def parse(provider, out, i, opts):
    ans = out["answers"].get(f"q{i}") if isinstance(out.get("answers"), dict) else None
    if ans is None or ans.get("type") != "choice":
        return None, (ans or {}).get("type", "missing")
    probs = ans["probabilities"]
    if isinstance(probs, list):                       # OpenAI-shaped list of {value, probability}
        probs = {p["value"]: p["probability"] for p in probs}
    return [float(probs.get(o, 0.0)) for o in opts], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS))
    ap.add_argument("--items", required=True)
    ap.add_argument("--image_root", required=True,
                    help="local directory mirroring $VDM_ROOT of the machine that built the items")
    ap.add_argument("--box_root", default=os.environ.get("VDM_ROOT", ""),
                    help="the $VDM_ROOT prefix stored in the items' image_path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", default=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    ap.add_argument("--limit_questions", type=int, default=0, help="0 = all; else whole images until this many")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = PROVIDERS[a.provider]
    key = load_env(a.env)[cfg["key"]]

    # one request per image; the reorderings of a question go to separate
    # requests (one per permutation index) so no request holds two orders of it
    by_img = collections.OrderedDict()
    for line in open(a.items):
        it = json.loads(line)
        tail = it["item_id"].rsplit(":", 1)[-1]
        by_img.setdefault((it["image_path"], tail if tail.startswith("perm") else ""), []).append(it)
    groups = list(by_img.items())
    if a.limit_questions:
        out_groups, n = [], 0
        for g in groups:
            if n >= a.limit_questions:
                break
            out_groups.append(g); n += len(g[1])
        groups = out_groups

    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if "error" not in r:
                done.add(r["item_id"])
    groups = [(p, its) for p, its in groups if not all(it["item_id"] in done for it in its)]
    groups = [(p[0], its) for p, its in groups]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    raw_path = a.out.replace(".jsonl", ".raw.jsonl")
    lock = threading.Lock()
    stats = collections.Counter()

    def run(path, its):
        local = os.path.join(a.image_root, os.path.relpath(path, a.box_root))
        img = open(local, "rb").read()
        fmt = "png" if img[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
        body, hdr = build_request(a.provider, cfg["model"], img, fmt, its)
        code, out, dt = post(cfg["url"], key, body, hdr)
        rows = []
        for i, it in enumerate(its):
            opts = options_of(it)
            base = {k: it[k] for k in KEEP} | {"n_options": len(opts), "provider": a.provider,
                                                "api_model": cfg["model"], "latency_s": dt,
                                                "questions_in_request": len(its)}
            if code != 200:
                rows.append(base | {"error": f"HTTP {code}: {str(out)[:300]}"}); continue
            p, why = parse(a.provider, out, i, opts)
            if p is None:
                rows.append(base | {"error": f"answer {why}"}); continue
            rows.append(base | {"probs": p, "prob_floor": FLOOR, "served_model": out.get("model"),
                                "lm_option_logits": [math.log(max(x, FLOOR)) for x in p]})
        with lock:
            with open(a.out, "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            with open(raw_path, "a") as f:
                f.write(json.dumps({"image_path": path, "item_ids": [it["item_id"] for it in its],
                                    "status": code, "latency_s": dt,
                                    "response": out if code == 200 else str(out)[:800]}) + "\n")
            stats["requests"] += 1; stats["ok" if code == 200 else "failed"] += 1
            if code == 200:
                stats["input_tokens"] += out.get("usage", {}).get("input_tokens", 0)
                stats["cost"] += float(out.get("usage", {}).get("cost", 0) or 0)

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, p, its) for p, its in groups]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 100 == 0:
                print(f"  {k}/{len(groups)} requests, {dict(stats)}, {time.time()-t0:.0f}s", flush=True)
    print(f"{a.provider} {os.path.basename(a.items)}: {dict(stats)} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

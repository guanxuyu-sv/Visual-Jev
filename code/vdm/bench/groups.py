"""Image groups for the latency sweep, without importing torch.

`sweep.py` and the vLLM baseline must time the same images in the same order;
this is the selection `sweep.load_groups` makes, kept dependency-free so the
vLLM environment can import it too.
"""
from __future__ import annotations

import collections
import json
import random


def load_groups(items_path: str, split: str, min_q: int, seed: int = 0):
    items = []
    with open(items_path) as f:
        for line in f:
            it = json.loads(line)
            if it["meta"].get("split") == split and it["intervention"] == "none":
                items.append(it)
    by_img: dict[str, list[dict]] = collections.defaultdict(list)
    for it in items:
        by_img[it["image_path"]].append(it)
    groups = [(k, v) for k, v in by_img.items() if len(v) >= min_q]
    random.Random(seed).shuffle(groups)
    return groups


def questions(its, n):
    return [{"qtype": it["qtype"], "instruction": it["instruction"],
             "candidates": it["candidates"], "item_id": it["item_id"]} for it in its[:n]]


def poisson_arrivals(rate: float, n: int, seed: int = 0) -> list[float]:
    """Offsets in seconds of n arrivals at `rate` per second, fixed by seed so
    every path under test faces the identical schedule."""
    rng = random.Random(seed * 1000003 + int(rate * 1000))
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def distinct_copy(img, k: int):
    """The k-th reuse of an image with one corner pixel nudged, so a prefix or
    multimodal cache cannot carry a previous group's work over to this one.
    k=0 is the image unchanged."""
    if k == 0:
        return img
    im = img.copy()
    r, g, b = im.getpixel((0, 0))[:3]
    im.putpixel((0, 0), ((r + k) % 256, (g + 7 * k) % 256, (b + 13 * k) % 256))
    return im


def summarise(lat, waits, first_arrival, last_finish, rate, n_q):
    s = sorted(lat)
    q = lambda p: 1000 * s[min(len(s) - 1, int(p * (len(s) - 1) + 0.5))]
    return {"offered_groups_per_s": rate, "n_groups": len(s), "p50_ms": q(0.5), "p95_ms": q(0.95),
            "p99_ms": q(0.99), "max_ms": 1000 * s[-1], "mean_ms": 1000 * sum(s) / len(s),
            "achieved_groups_per_s": len(s) / (last_finish - first_arrival),
            "achieved_q_per_s": n_q * len(s) / (last_finish - first_arrival),
            "mean_queue_wait_ms": 1000 * sum(waits) / len(waits) if waits else None}

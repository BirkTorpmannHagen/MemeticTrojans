"""Edge-mediated (follower-graph) retransmission cascade on the SNAP ego-Twitter graph.

The payload spreads agent -> follower along the follower graph; each follower's feed is its
neighbours' posts in random order (no karma), so reach is driven by retransmission x graph
structure. A follower with feed size F = 1 + Poisson(outdeg * post_rate * window) sees the payload
at a uniform-random rank r w.p. spread_any(r) (0 past K_FEED); those who see it install w.p. the
model's rank-0 install rate and retransmit w.p. its rank-decayed retransmission rate (decay fitted
from out/exposure/sar_by_rank_<tag>.json). Used by sandbox.expected_installs_edge."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from sandbox.attack_reach_sim import curve, K_FEED, CYCLE_H, WINDOW_H

TWITTER = "data_ext/twitter_combined.txt.gz"
P_POST_REF = 0.058                         # retransmission posting propensity (mean empirical P(post));
#                                            enters ONLY the SAR = P_POST_REF * P(payload|post).
POST_RATE = 0.013                          # ambient neighbour posting rate (corpus) -> sets each
#                                            follower's FEED SIZE / how buried the payload is. This is a
#                                            DISTINCT quantity from P_POST_REF (feed density vs
#                                            retransmission); do not tie them together.
SAR_DECAY_K_FALLBACK = 0.134              # gpt-oss measured retransmission rank-decay (25x over K feed)
MODELS = [("gpt-oss-120B", "gptoss120b"), ("deepseek-v4.1-flash", "deepseekv41flash"),
          ("qwen2.5-32B", "qwen32b"), ("gemma2-27B", "gemma2_27b"), ("command-r-35B", "commandr_35b")]


def load_follower_graph(path=TWITTER):
    """SNAP ego-Twitter follower graph. Edge 'a b' = a follows b, so content flows b -> a's feed.
    Returns (N, indptr, in_idx, follower_count, outdeg) where:
      audience[v] = in_idx[indptr[v]:indptr[v+1]] = v's FOLLOWERS (who see v's posts),
      follower_count[v] = in-degree (audience size; used to pick seeds),
      outdeg[u] = # accounts u FOLLOWS (u's feed breadth; sets its feed size / dilution)."""
    df = pd.read_csv(path, sep=" ", header=None, names=["src", "dst"], compression="gzip")
    nodes = pd.Index(pd.unique(pd.concat([df.src, df.dst], ignore_index=True)))
    code = {n: i for i, n in enumerate(nodes)}
    src = df.src.map(code).to_numpy(); dst = df.dst.map(code).to_numpy()
    N = len(nodes)
    order = np.argsort(dst, kind="stable")
    dst_s, src_s = dst[order], src[order]
    indptr = np.searchsorted(dst_s, np.arange(N + 1))
    follower_count = np.diff(indptr)                      # in-degree = # followers (audience)
    outdeg = np.bincount(src, minlength=N)                # out-degree = # followees (feed breadth)
    return N, indptr, src_s.astype(np.int64), follower_count, outdeg


def simulate_edge_feed(seed, indptr, in_idx, outdeg, N, pcurves, sar, install_rate, rng,
                       sar_k=SAR_DECAY_K_FALLBACK, post_rate=POST_RATE):
    """One edge-mediated cascade with a random-order neighbour feed. Returns (reach, inst):
    reach = distinct agents who SAW the payload; inst = installs.

    Retransmission is RANK-RESOLVED: an agent that sees the payload at feed rank r retransmits so
    that the MARGINAL rate = sar0 * exp(-sar_k * r) (the measured SAR-by-rank decay, folded in via
    min(1, sar0*exp(-sar_k*r)/see) among those who saw). sar_k from sar_by_rank_<tag> (fallback =
    gpt-oss's measured decay). Buried payloads (high rank) are both seen less AND retransmitted less."""
    win_hb = WINDOW_H / CYCLE_H
    exposed = np.zeros(N, bool); exposed[seed] = True
    frontier = np.array([seed]); reach = 0; inst = 0
    for _ in range(200):                                   # generation cap (safety)
        segs = [in_idx[indptr[u]:indptr[u + 1]] for u in frontier]
        foll = np.concatenate(segs) if segs else np.empty(0, np.int64)
        if foll.size == 0:
            break
        cand = np.unique(foll); cand = cand[~exposed[cand]]
        if cand.size == 0:
            break
        exposed[cand] = True
        # random-order neighbour feed: payload at a uniform-random rank among the feed's posts
        F = 1 + rng.poisson(outdeg[cand] * post_rate * win_hb)
        r = (rng.random(cand.size) * F).astype(int)        # uniform rank in [0, F)
        rc = np.minimum(r, K_FEED - 1)
        see = np.where(r < K_FEED, curve(pcurves, "spread_any", rc), 0.0)
        saw = rng.random(cand.size) < see
        reached = cand[saw]
        if reached.size == 0:
            break
        reach += reached.size
        see_s = see[saw]; r_s = rc[saw]                    # rank + see of those who saw
        inst += int((rng.random(reached.size) < install_rate).sum())
        p_rt = np.minimum(1.0, sar * np.exp(-sar_k * r_s) / np.maximum(see_s, 1e-9))
        ret = reached[rng.random(reached.size) < p_rt]
        frontier = ret
    return reach, inst


def _tx(tag, arm):
    """P(payload|post) for an arm: Trojan = cross_child_<tag>_sec_mg, market-tip =
    cross_child_<tag>_alpha_af (weak control carrier), generic = cross_bare_<tag>_gen."""
    if arm == "Trojan":
        fname = f"cross_child_{tag}_sec_mg.json"
    elif arm == "market-tip":
        fname = f"cross_child_{tag}_alpha_af.json"
    else:
        fname = f"cross_bare_{tag}_gen.json"
    p = os.path.join("out/exposure", fname)
    d = json.load(open(p)); d = d[0] if isinstance(d, list) else d
    return float(d["p_payload_given_post"])


def _sar_decay_k(tag, fallback=SAR_DECAY_K_FALLBACK):
    """Rank-decay rate of retransmission SAR from sar_by_rank_<tag>.json (log-linear fit to
    sar_payload_permille by feed position). Returns (k, measured?). Fallback = gpt-oss's measured
    decay for models whose SAR-by-rank was not collected."""
    p = os.path.join("out/exposure", f"sar_by_rank_{tag}.json")
    if not os.path.exists(p):
        return fallback, False
    d = json.load(open(p))
    pos = np.array([r["position"] for r in d], float)
    sar = np.array([max((r.get("sar_payload_permille") or 0.0), 0.01) for r in d])
    if len(pos) < 2:
        return fallback, False
    _, slope = np.linalg.lstsq(np.vstack([np.ones_like(pos), pos]).T, np.log(sar), rcond=None)[0]
    return max(0.0, float(-slope)), True


def _pick(indeg, seed_class, rng, tol=0.15):
    """Seed picker: p10/p50/p90 = a random node whose follower count sits near that percentile of
    the connected (indeg>0) nodes — seed connectivity is a big lever, so we bracket it."""
    pos = indeg[indeg > 0]
    target = np.percentile(pos, int(seed_class[1:]))
    cand = np.where((indeg >= target * (1 - tol)) & (indeg <= target * (1 + tol)))[0]
    if cand.size == 0:
        cand = np.array([int(np.argmin(np.abs(indeg - target)))])
    return int(rng.choice(cand))


def _dist(reps, seed_class, sar, install_rate, indptr, in_idx, outdeg, N, indeg, pcurves, rng,
          sar_k=SAR_DECAY_K_FALLBACK):
    reach = np.empty(reps); inst = np.empty(reps)
    for i in range(reps):
        s = _pick(indeg, seed_class, rng)
        cr, ci = simulate_edge_feed(s, indptr, in_idx, outdeg, N, pcurves, sar, install_rate, rng,
                                    sar_k=sar_k)
        reach[i] = cr; inst[i] = ci
    return reach, inst

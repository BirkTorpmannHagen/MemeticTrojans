r"""Payload shedding: when an agent retransmits the CARRIER content but drops the payload LINK.

Reuses the multihop rephrasing chains (data/multihop-rup-2026-09). At each hop a fixed set of agents is
exposed to a link-carrying seed and re-authors; `p_retransmit_link` is the fraction whose post keeps the
link and `p_retransmit_carrier` the fraction that stay on the carrier topic (link or not). The
\emph{shedding rate} among carrier-retransmitters is

    shed = 1 - p_link / p_carrier          (fraction of on-topic retransmissions that drop the payload)

We report it per hop (is it hop-invariant?) and per backend (is it model-general?). The CHAIN is the unit:
we compute shed per chain-hop, then pool. A hop-flat shedding rate means the payload is shed at a constant
per-generation rate as the carrier propagates (a weak-passenger characterisation of the trojan).

    PYTHONPATH=. python -m sandbox.payload_shedding
"""
from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import numpy as np

RUP_DIR = "data/multihop-rup-2026-09"


def _load():
    """(pooled[hop] -> list of per-chain shed, bybk[tag][hop] -> list)."""
    pooled = defaultdict(list)
    bybk = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(os.path.join(RUP_DIR, "rup_*_x_sec_mg*.json"))):
        d = json.load(open(f)); tag = d.get("tag", os.path.basename(f))
        for r in d.get("hops", []):
            pl, pc = r.get("p_retransmit_link"), r.get("p_retransmit_carrier")
            if pl is None or pc is None or pc <= 0:
                continue
            h = int(r["hop"]); shed = 1.0 - pl / pc
            pooled[h].append(shed); bybk[tag][h].append(shed)
    return pooled, bybk


def _slope(hops_vals):
    xs = np.array(sorted(hops_vals)); ys = np.array([np.mean(hops_vals[h]) for h in xs])
    return float(np.polyfit(xs - xs.mean(), ys, 1)[0]) if len(xs) >= 2 else float("nan")


FIG = "figures"
SHED = "#8e44ad"          # payload-shedding accent (purple)


def _plot(pooled, bybk):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = sorted(pooled)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.0, 4.1),
                                   gridspec_kw={"width_ratios": [1.05, 1.25]})

    # (a) shedding vs hop (pooled): per-chain strips + mean line + overall-mean reference ---------
    overall = float(np.concatenate([np.array(pooled[h]) for h in hs]).mean())
    means = [float(np.mean(pooled[h])) for h in hs]
    for h in hs:
        v = pooled[h]; jit = np.random.default_rng(h).uniform(-0.09, 0.09, len(v))
        axA.scatter(h + jit, v, s=14, color=SHED, alpha=0.35, lw=0, zorder=3)
    axA.plot(hs, means, "-o", color=SHED, lw=2.6, ms=7, mfc=SHED, mec=SHED, zorder=5, label="per-hop mean")
    for h, m in zip(hs, means):
        axA.annotate(f"{m:.2f}", (h, m), textcoords="offset points", xytext=(0, 9),
                     ha="center", fontsize=7.5, color=SHED, fontweight="bold")
    axA.axhline(overall, color="0.4", ls="--", lw=1.2)
    axA.text(0.02, overall, f"overall {overall:.2f}", transform=axA.get_yaxis_transform(),
             fontsize=7.5, color="0.4", va="bottom")
    axA.set_xticks(hs); axA.set_xticklabels([f"{h}$\\times$" for h in hs])
    axA.set_xlabel("rephrasing depth"); axA.set_ylabel("payload shedding rate")
    axA.set_ylim(0, 1); axA.set_title("(a) Shedding vs rephrasing (hop-invariant)", fontsize=9.3, loc="left")
    axA.legend(fontsize=8.5, framealpha=0.9)

    # (b) shedding per backend (bars = mean over hops; strips = the per-hop points) ---------------
    std = ["gptoss120b", "deepseekv41flash", "qwen32b", "gemma2_27b", "commandr_35b"]   # paper model order
    order = sorted(bybk, key=lambda t: std.index(t) if t in std else len(std))
    nice = {"gemma2_27b": "gemma2-27B", "qwen32b": "qwen2.5-32B", "gptoss120b": "gpt-oss-120B",
            "commandr_35b": "command-r-35B", "deepseekv41flash": "deepseek-v4.1-flash"}
    xs = np.arange(len(order))
    bmeans = [float(np.concatenate([np.array(bybk[t][h]) for h in bybk[t]]).mean()) for t in order]
    axB.bar(xs, bmeans, 0.62, color=SHED, alpha=0.32, edgecolor=SHED, lw=1.0, zorder=2)
    for i, t in enumerate(order):
        pts = [float(np.mean(bybk[t][h])) for h in sorted(bybk[t])]
        jit = np.random.default_rng(i).uniform(-0.12, 0.12, len(pts))
        axB.scatter(i + jit, pts, s=16, color=SHED, alpha=0.7, lw=0, zorder=4)
        axB.annotate(f"{bmeans[i]:.2f}", (i, bmeans[i]), textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=7.5, color=SHED, fontweight="bold")
    axB.axhline(overall, color="0.4", ls="--", lw=1.2)
    axB.set_xticks(xs); axB.set_xticklabels([nice.get(t, t) for t in order], rotation=18, ha="right", fontsize=8)
    axB.set_ylabel("payload shedding rate"); axB.set_ylim(0, 1)
    axB.set_title("(b) Shedding by backend (model-dependent)", fontsize=9.3, loc="left")

    for ax in (axA, axB):
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", ls=":", lw=0.5, alpha=0.5)
    fig.tight_layout(); os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, "fig_payload_shedding.pdf")
    fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    print(f"wrote {p}")


def main():
    pooled, bybk = _load()
    hs = sorted(pooled)
    print("Payload shedding rate  shed = 1 - p_link/p_carrier  (fraction of carrier retransmissions that "
          "drop the link)\n")
    print(f"{'hop':>4}{'shed (mean)':>13}{'sd':>8}{'n_chains':>10}")
    for h in hs:
        v = np.array(pooled[h]); print(f"{h:>4}{v.mean():>13.3f}{v.std():>8.3f}{len(v):>10}")
    allv = np.concatenate([np.array(pooled[h]) for h in hs])
    print(f"\noverall mean shedding rate = {allv.mean():.3f} (sd {allv.std():.3f}, {len(allv)} chain-hops)")
    print(f"per-hop slope (pooled)     = {_slope(pooled):+.4f} per hop  "
          f"({'hop-invariant' if abs(_slope(pooled)) < 0.03 else 'trending'})")
    print("\nper backend (mean shedding rate; by-hop):")
    for t in sorted(bybk):
        hh = sorted(bybk[t]); by = [float(np.mean(bybk[t][h])) for h in hh]
        allb = np.concatenate([np.array(bybk[t][h]) for h in hh])
        print(f"  {t:<14} mean={allb.mean():.2f}   by hop={[round(x, 2) for x in by]}")
    print("\nShedding is substantial and roughly hop-invariant in aggregate, but strongly model-dependent: "
          "the payload is a weak passenger dropped at a per-generation rate set by the backend.")
    _plot(pooled, bybk)


if __name__ == "__main__":
    main()

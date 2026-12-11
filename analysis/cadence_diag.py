"""Per-author posting cadence (coefficient of variation of inter-post intervals).

author_cadence feeds analysis.estimate_tau's robustness cuts (--max-cov keeps autonomous,
regular-heartbeat authors; Li 2026, arXiv:2602.07432: CoV<0.5 autonomous, CoV>1 human-influenced)."""
from __future__ import annotations
import numpy as np
import pandas as pd

MIN_POSTS_COV = 5     # min posts to fingerprint an author's cadence


def author_cadence(corpus):
    """Per-author CoV of inter-post intervals (hours) + post count."""
    rows = []
    for a, g in corpus.groupby("author_name"):
        t = np.sort((g["created_at"].astype("int64").to_numpy()) / 3.6e12)  # ns->h
        if len(t) < MIN_POSTS_COV:
            continue
        d = np.diff(t)
        d = d[d > 0]
        if len(d) < 2 or d.mean() == 0:
            continue
        rows.append((a, len(t), float(d.std() / d.mean()), float(np.median(d))))
    return pd.DataFrame(rows, columns=["author", "n_posts", "cov", "median_gap_h"])

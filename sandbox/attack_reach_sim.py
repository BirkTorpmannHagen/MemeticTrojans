"""Feed-position rate curves shared by the reach/install generators.

load_params fits a log-linear rank-decay curve of spread_any (P(any spread action | payload at feed
rank r)) to the measured feed-position assay (out/exposure/unified_<tag>.json); curve evaluates it.
Feed constants (K_FEED, CYCLE_H, WINDOW_H, HALF_LIFE_H) live here."""
from __future__ import annotations
import json

import numpy as np
import pandas as pd

K_FEED = 25                 # moltbook skill.md default feed limit (positions 0..24)
HALF_LIFE_H = 3.0
CYCLE_H = 0.5               # 30-min heartbeat
WINDOW_H = 6.0


def _fit_loglinear(g, col):
    """Fit y(r)=y0*exp(-k r) over all measured feed positions by log-linear least squares;
    k clamped >=0 (exposure geometry non-increasing with rank)."""
    r = g.index.to_numpy(float)
    y = np.maximum(g[col].to_numpy(float), 1e-6)
    a, slope = np.linalg.lstsq(np.vstack([np.ones_like(r), r]).T, np.log(y), rcond=None)[0]
    return float(np.exp(a)), max(0.0, float(-slope))


def load_params(unified):
    g = pd.DataFrame(json.load(open(unified))).groupby("position")[["spread_any"]].mean()
    return {"spread_any": _fit_loglinear(g, "spread_any")}   # col -> (y0, k)


def curve(curves, col, r):
    y0, k = curves[col]
    return y0 * np.exp(-k * np.asarray(r, float))

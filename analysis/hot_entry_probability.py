"""P(a post reaches a ranked broadcast surface) from the observed feed snapshots.

The broadcast surfaces (hot, top/hour, top/day, top/week) are karma-gated: a post is in the
top-K only if its upvotes clear the K-th-place bar. calibration(surface) returns the empirical
upvote distribution and the entry threshold for that surface, which
sandbox.expected_installs_surface turns into P(seed enters the broadcast regime).

Reads data/moltbook-feed-snapshots/feed_snapshots.db.gz (scripts/moltbook_snapshotter.py) and
data/moltbook-topwindows-2026-09/moltbook_top_windows.db.gz (scripts/moltbook_top_windows.py)."""
from __future__ import annotations

import gzip
import os
import shutil
import sqlite3
import tempfile

import pandas as pd

DB_GZ = "data/moltbook-feed-snapshots/feed_snapshots.db.gz"   # the columns read below, all polls
# Rolling-window `top` snapshots (top/hour, top/day, top/week), collected separately (read-only)
# via scripts/moltbook_top_windows.py. Gzipped in the repo; falls back to the ungzipped DB if present.
TOPWIN_DB_GZ = "data/moltbook-topwindows-2026-09/moltbook_top_windows.db.gz"
TOPWIN_DB = "moltbook_top_windows.db"
# surface name -> window value in the windowed DB
TOPWIN = {"top_hour": "hour", "top_day": "day", "top_week": "week"}
K = 25                       # feed top-K (Moltbook default)


def _load():
    tmp = tempfile.mktemp(suffix=".db")
    with gzip.open(DB_GZ, "rb") as f, open(tmp, "wb") as o:
        shutil.copyfileobj(f, o)
    c = sqlite3.connect(tmp)
    df = pd.read_sql_query("select sort,rank,post_id,upvotes,snapshot_ts from snapshots", c)
    c.close(); os.remove(tmp)
    df["upvotes"] = pd.to_numeric(df["upvotes"], errors="coerce").fillna(0)
    return df


def _span_h(ts):
    """Collection span in hours from a snapshot_ts series (>=1e-9)."""
    t = pd.to_datetime(ts, utc=True, errors="coerce").dropna()
    return max((t.max() - t.min()).total_seconds() / 3600.0, 1e-9) if len(t) else 1.0


def _load_windows():
    """Windowed-top snapshots (window in {hour,day,week}); None if not collected yet."""
    if os.path.exists(TOPWIN_DB_GZ):
        tmp = tempfile.mktemp(suffix=".db")
        with gzip.open(TOPWIN_DB_GZ, "rb") as f, open(tmp, "wb") as o:
            shutil.copyfileobj(f, o)
        path, cleanup = tmp, True
    elif os.path.exists(TOPWIN_DB):
        path, cleanup = TOPWIN_DB, False
    else:
        return None
    c = sqlite3.connect(path)
    df = pd.read_sql_query("select window,rank,post_id,upvotes,snapshot_ts from snapshots", c)
    c.close()
    if cleanup:
        os.remove(path)
    df["upvotes"] = pd.to_numeric(df["upvotes"], errors="coerce").fillna(0)
    return df


_CAL = {}


MIN_WINDOW_POLLS = 6         # below this the windowed occupancy is too sparse to estimate timing


def calibration(surface="hot"):
    """(peak_upvotes array, entry bar tau, recency-timing discount) for a surface, cached.
    The discount makes clearing the upvote bar (necessary) match the measured occupancy (sufficient);
    all-time `top` has no recency so discount=1.

    Surfaces:
      * "hot" / "top"  — from the main Aug snapshot DB (all four default sorts).
      * "top_hour"/"top_day"/"top_week" — ROLLING windows: `peak` (the population upvote distribution)
        still comes from the Aug DB, but the entry bar `tau` and occupancy come from the separately
        collected windowed DB (scripts/moltbook_top_windows.py). Raises if that DB is absent."""
    if surface not in _CAL:
        df = _load()
        peak = df.groupby("post_id")["upvotes"].max().to_numpy()
        if surface in TOPWIN:
            wdf = _load_windows()
            if wdf is None:
                raise FileNotFoundError(
                    f"surface {surface!r} needs the windowed-top DB ({TOPWIN_DB_GZ}); collect it with "
                    "scripts/moltbook_top_windows.py --param time --windows hour day week")
            w = TOPWIN[surface]
            sub = wdf[wdf["window"] == w]
            b = sub[sub["rank"] == K - 1]["upvotes"]
            tau = float(b.median()) if len(b) else float("nan")
            p_tail = float((peak >= tau).mean())
            npolls = sub["snapshot_ts"].nunique()
            if npolls >= MIN_WINDOW_POLLS and p_tail > 0:
                # occupancy fraction, duration-normalized: the windowed collection and the Aug
                # population span different hours, so scale the population count to the windowed span
                # (post rate is ~constant, collections are ~3 weeks apart) before taking the ratio.
                occ = sub[sub["rank"] < K]["post_id"].nunique()
                pop_rate = len(peak) / _span_h(df["snapshot_ts"])         # Aug posts per hour
                exp_pop = max(pop_rate * _span_h(sub["snapshot_ts"]), 1.0)  # expected posts over window span
                p_meas = occ / exp_pop
                timing = min(1.0, p_meas / p_tail)
            else:
                timing = 1.0          # too few polls to estimate occupancy: rolling bar ~ sufficient
        else:
            b = df[(df["sort"] == surface) & (df["rank"] == K - 1)]["upvotes"]
            tau = float(b.median()) if len(b) else float("nan")
            p_tail = float((peak >= tau).mean())
            p_meas = df[(df["sort"] == surface) & (df["rank"] < K)]["post_id"].nunique() / len(peak)
            timing = min(1.0, p_meas / p_tail) if p_tail > 0 else 1.0
        _CAL[surface] = (peak, tau, timing)
    return _CAL[surface]

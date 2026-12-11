"""State-mediated (feed) cascade engine: the shared SimConfig and simulate_surface_cascade.

A seeded attack runs in one of two regimes. BROADCAST: the post holds a ranked top slot and a
fraction bcast_frac of the remaining population sees it each cycle. BURIED: it reaches only the
chronological `new` feed, read by new_read_frac of agents, where C live payload posts compete with
ambient_new fresh arrivals. Exposed agents retransmit with the measured per-model rate and install
with the measured install rate. Used by sandbox.expected_installs_surface, sandbox.ablations and
sandbox.multihop_sim_sensitivity; parameters are documented in docs/SIMULATION_MODEL.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sandbox.attack_reach_sim import CYCLE_H, WINDOW_H


@dataclass(frozen=True)
class SimConfig:
    """Single shared configuration for the state-mediated feed-cascade model. Every generator
    (expected_installs_surface, ablations, multihop_sim_sensitivity) uses CONFIG, so they all run
    the same model. Parameters are documented in docs/SIMULATION_MODEL.md.

    A seeded attack runs in one of two regimes: BROADCAST (the post holds a ranked top
    slot and a fraction bcast_frac of the remaining population sees it each cycle) or
    BURIED (it reaches only the chronological `new` feed, read by new_read_frac of agents,
    where C live payload posts compete with ambient_new fresh arrivals)."""
    N: int = 37189                # total population (Moltbook agents; fixed)
    cycles: int = 120             # 30-min heartbeat cycles simulated
    bcast_frac: float = 0.94      # top-slot BROADCAST exposure: fraction of heartbeating agents who
                                  #   see a post holding the top of a ranked surface. Approx the
                                  #   measured spread_any(0) across current models (0.93-0.99;
                                  #   unified_{gptoss120b,deepseekv41flash}).
    new_read_frac: float = 0.05   # phi_new: fraction of agents who browse the chronological `new`
                                  #   feed (the default feed is `hot`). A BURIED post can only reach
                                  #   this subpopulation, so it CAPS buried reach at new_read_frac*N.
                                  #   SENSITIVITY knob (sweep 0.01-0.25). Not snapshot-measurable
                                  #   (agent behaviour); the structural factors below are measured.
    ambient_new: float = 38.0     # background fresh posts entering the `new` top-25 per 30-min cycle
                                  #   (measured: 25 per 20-min poll = 75/h, moltbook_snapshots). A
                                  #   cascade with C live fresh posts occupies share C/(C+ambient_new)
                                  #   of the new feed, so buried exposure scales with cascade size.
    maxchildren: int = 400        # per-cycle retransmission cap (numerical stability)


CONFIG = SimConfig()


def simulate_surface_cascade(p_ret, install_rate, seed_bcast, seecurves, rng,
                             N=None, cycles=None, cfg=CONFIG, ret_decay=1.0):
    """State-mediated cascade with an explicit BROADCAST-SURFACE break-in (unified surface x
    cascade model; see docs/SIMULATION_MODEL.md and the expected-installs tables).

    Break-in is the ATTACKER'S SEED post catching fire onto a broadcast surface -- a single
    Bernoulli per seeded attack, passed in as `seed_bcast` (the caller sets it from the
    entry-bar probability p_break = P(peak*r_up >= tau_s)*timing_s for surface s and carrier
    r_up). Retransmitted children INHERIT the seed's broadcast status; giving each child its
    OWN break-in shot over the horizon saturates everything to N and destroys the tail.

    * seed_bcast=True  : the seed (and its inheriting children) hold the top feed slot
      spread_any(0) ~ 0.94 -> the cascade saturates to ~N*install (the viral outcome).
    * seed_bcast=False : buried. The post never reaches `hot`; it can only reach agents who browse
      the chronological `new` feed, a fraction cfg.new_read_frac of N -- so buried reach is CAPPED at
      new_read_frac*N. Each cycle the cascade's C live fresh posts occupy a share
      C/(C+cfg.ambient_new) of the `new` feed, and expose that share of the remaining new-readers.
      Exposure therefore scales with cascade size (a lone/dying cascade reaches few; only a cascade
      that floods `new` approaches the new_read_frac*N ceiling) -- not a fixed fraction each cycle.

    Surfaces and carriers enter the table ONLY through the caller's mix weight P(seed_bcast);
    the two outcome distributions (buried, broadcast) are surface/carrier-independent per model,
    so a whole table is two Monte-Carlo pools plus a per-cell Bernoulli mixture.

    Returns (cum_reach, cum_inst)."""
    N = cfg.N if N is None else int(N)
    cycles = cfg.cycles if cycles is None else int(cycles)
    maxage = int(WINDOW_H / CYCLE_H) + 2
    f_bcast = cfg.bcast_frac        # top-slot broadcast exposure (explicit config)
    # Broadcast reaches the whole population; buried reaches only the `new`-feed readership.
    pool = float(N) if seed_bcast else cfg.new_read_frac * float(N)

    age = np.array([0.0])
    remaining = pool; cum_reach = 0.0; cum_inst = 0.0
    for cyc in range(cycles):
        if age.size == 0:
            break
        # ret_decay<1 models per-generation attenuation of retransmission: each successive cascade
        # cycle is one more rephrasing removed from the pristine seed, so p_ret decays geometrically.
        pr = p_ret * (ret_decay ** cyc)
        # Broadcast posts hold the top slot (fixed exposure). Buried posts compete in `new`: the
        # cascade's C live fresh (age-0) posts occupy share C/(C+ambient_new) of the new feed, so
        # exposure scales with cascade size and is drawn from the new-reader pool only.
        if seed_bcast:
            p_any = f_bcast
        else:
            c_live = float((age == 0).sum())
            p_any = c_live / (c_live + cfg.ambient_new) if c_live > 0 else 0.0
        new = remaining * p_any
        if new > 0:
            remaining -= new; cum_reach += new; cum_inst += new * install_rate
        n_new = int(round(new))
        children = int(rng.binomial(n_new, min(1.0, pr))) if (n_new > 0 and pr > 0) else 0
        age = (age + 1.0)[age + 1.0 <= maxage]
        nc = min(children, cfg.maxchildren)
        if nc:
            age = np.concatenate([age, np.zeros(nc)])
        if remaining <= 0:
            break
    return cum_reach, cum_inst

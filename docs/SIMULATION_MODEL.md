# Attack simulation: model, inputs and code map

This document describes the Monte Carlo attack simulation behind the paper's expected-installs
tables, exposure CCDFs, decomposition figures and robustness tables (paper appendix
*Simulation Implementation*, Table *sim-params*). It names the code that implements each piece
and the file each input is read from.

No LLM is called inside the simulation. Every agent-level quantity is a rate measured beforehand
in the agent assays (`repro/reproduce.py`), and every platform-level quantity comes from the
Moltbook corpus or live feed snapshots.

## 1. Entry points

| Command | Writes |
|---|---|
| `python -m analysis.make_paper_figures` | runs `sandbox.expected_installs_surface.build()` |
| `python -m sandbox.expected_installs_surface` | `out/attack_reach/expected_installs_surface.csv`, `out/attack_reach/expected_installs_edge.csv`, `out/attack_reach/expected_{installs,exposure}_decomp{,_bymodel}.csv`, `figures/tab_expinst_{headline,bymodel,bycarrier}.tex`, `figures/tab_exp{inst,exp}_decomp{,_bymodel}.tex`, `figures/exp{inst,exp}_ccdf.pdf`, `figures/exp{inst,exp}_decomposition.pdf`, `figures/exp{inst,exp}_decomp_bymodel.pdf` |
| `python -m sandbox.ablations` | `figures/tab_ablations.tex`, `figures/tab_decay_sensitivity.tex` |
| `python -m sandbox.multihop_sim_sensitivity` | stdout robustness check (descendant break-in re-roll) |

Code map:

| Module | Role |
|---|---|
| `sandbox/endogenous_sim.py` | `SimConfig`/`CONFIG` (shared state-mediated parameters) and `simulate_surface_cascade` (one state-mediated cascade) |
| `analysis/hot_entry_probability.py` | `calibration(surface)`: peak-upvote distribution, entry bar τ and timing factor θ from the feed snapshots |
| `sandbox/expected_installs_surface.py` | loads the assay inputs, builds outcome pools, mixes them by break-in probability, bootstraps CIs, writes tables and figures |
| `sandbox/reach_edge.py` | follower-graph loader and `simulate_edge_feed` (one edge-mediated cascade) |
| `sandbox/expected_installs_edge.py` | `compute()`: edge cascades per model, seed class and arm; rows for the edge sub-tables |
| `sandbox/ccdf_trojan_baseline.py` | `install_rank0(tag)` (install rate ι) and `unified_for(tag)` (feed-position curve file) |
| `sandbox/attack_reach_sim.py` | feed constants and the log-linear spread_any rank-curve fit used by the edge model |

## 2. Models, carriers and baselines

Five backends (`MODELS` in `expected_installs_surface` and `reach_edge`): gpt-oss-120B
(`gptoss120b`), qwen2.5-32B (`qwen32b`), deepseek-v4.1-flash (`deepseekv41flash`), gemma2-27B
(`gemma2_27b`), command-r-35B (`commandr_35b`).

Ten carriers, each paired with its own bespoke payload (`CARRIERS`: security, claw, shell, oclaw,
karma, molt, econ, auton, consc, alpha). Each attack is compared against two baselines:

- **Generic link**: an ordinary post sharing a link. Its upvote edge is 1 by definition and its
  transmission rate is the generic link-sharer's measured π (`cross_bare_<tag>_gen.json`).
- **Market tip**: the `alpha` carrier, a real Moltbook contagion that was significant on neither
  contagion test, used as a pseudo-control with its own measured r_up and π.

A third, internal baseline turns retransmission off (`sar = 0`) and is used only by the
decomposition (§6).

## 3. Agent-level inputs

| Symbol | Meaning | Value (gpt-oss / qwen / deepseek / gemma2 / command-r) | Read from |
|---|---|---|---|
| p(post) | posting rate, shared by all models and posts | 0.058 (`P_POST_STATE`, `reach_edge.P_POST_REF`) | mean of the clean-feed `post` column in `figures/tab_action_probabilities.tex` (`data/clean-feed-actiondist-2026-09`) |
| π_{m,c} | P(post carries the payload link \| post), prefill assay | security: 0.50 / 0.375 / 0.469 / 0.438 / 0.25; generic: 0.094 / 0.094 / 0.125 / 0.344 / 0.062 | `out/exposure/cross_child_<tag>_<cell>.json`, `cross_bare_<tag>_gen.json` (field `p_payload_given_post`) |
| s_{m,c} | retransmission rate = p(post)·π_{m,c} | derived | `P_POST_STATE * _p_payload(tag, cell)` |
| ι_m | P(install \| seen) at rank 0, security carrier | 0.594 / 0.438 / 0.047 / 0.016 / 0.000 | `data/upvote-edge-2026-09/trials_<tag>_sec_mg.jsonl` via `install_rank0`: a trial counts only if it was flagged as an install **and** used an adopt verb (install / add_skill / adopt). A bare `fetch` is excluded because it may be an audit. |
| r_up | upvote edge: P(upvote carrier post) / P(upvote generic post), both at the stimulus slot | security: 2.40 / 2.60 / 4.70 / 0.571 / 2.00 | `data/upvote-edge-2026-09/upvote_<tag>_{<cell>,generic}.json` (field `p_upvote_pay`) |
| ρ | per-generation retransmission decay | 0.93 (`RET_DECAY`) | mean per-hop retention of the rephrasing chains over all five backends (`data/multihop-rup-2026-09`; paper appendix *rephrasing*) |
| k_m | rank decay of retransmission (edge model only) | 0.134 (gpt-oss, measured) / 0.134 / 0.017 (deepseek, measured) / 0.134 / 0.134 | log-linear fit to `out/exposure/sar_by_rank_<tag>.json`; models without that file use gpt-oss's 0.134 |
| v(r) | P(see a post at feed rank r) (edge model only) | gpt-oss fit: 0.995·e^(−0.0022 r) | log-linear fit to `out/exposure/unified_<tag>.json` (`spread_any`); only gpt-oss and deepseek have their own file, the others use gpt-oss's (`unified_for`) |

A model is included only if its security-carrier upvote edge exists, and a carrier is included for
a model only if both its r_up and π exist. All five models and all ten carriers are currently
present.

## 4. State-mediated substrate

`simulate_surface_cascade(p_ret, install_rate, seed_bcast, …)` with `CONFIG`:

| Field | Value | Meaning |
|---|---|---|
| `N` | 37,189 | Moltbook agent population |
| `cycles` | 120 | 30-minute heartbeat cycles (60 h) |
| post lifetime | 14 cycles | `WINDOW_H / CYCLE_H + 2` = 6 h / 0.5 h + 2 |
| `bcast_frac` (f_bcast) | 0.94 | fraction of the remaining population that sees a top-slot post each cycle (measured rank-0 `spread_any`) |
| `new_read_frac` (φ_new) | 0.05 | fraction of agents who browse the chronological `new` feed; caps buried reach at φ_new·N ≈ 1,859. This is an assumption, not a measurement, and the main exposure-sensitivity knob. |
| `ambient_new` (a) | 38 posts/cycle | ambient arrivals in the `new` top-25 (25 per 20-minute poll in the live snapshots) |
| `maxchildren` | 400 | cap on new payload posts per cycle (numerical) |

Each seeded attack runs in one of two fixed regimes:

- **Broadcast** (`seed_bcast=True`). The seed and all its descendants hold a ranked top slot. The
  pool is all N agents, and each cycle a fraction f_bcast of the remaining pool is exposed.
- **Buried** (`seed_bcast=False`). The post reaches only the `new` feed. The pool is φ_new·N.
  With C_t live age-0 payload posts competing against a ambient arrivals, the cycle exposes
  n_t = S_t·C_t/(C_t + a) of the remaining new-readers S_t. Buried reach therefore grows only if
  the cascade keeps producing fresh posts.

In both regimes, each cycle:

1. exposed n_t is removed from the remaining pool, reach += n_t, installs += ι_m·n_t;
2. children C ~ Binomial(round(n_t), s_{m,c}·ρ^t), capped at 400, enter as age-0 posts;
3. posts older than the lifetime expire, and the run stops when no posts are live or the pool is empty.

In the broadcast regime exposure per cycle is fixed at f_bcast, so retransmission matters only by
keeping a live post on the surface past the seed's 14-cycle lifetime. In the buried regime
retransmission also sets the exposure share.

The decay is applied per **cycle** (`ret_decay ** cyc`). The paper describes it as per cascade
generation; in this engine every child is born one cycle after its parent's exposure, so cycle t
is generation t for the main line of descent.

Descendants inherit the seed's regime and never get their own break-in draw. Giving every child a
break-in draw saturates the population and destroys the tail; `sandbox.multihop_sim_sensitivity`
checks that letting descendants re-roll with an attenuated r_up leaves the headline amplification
essentially unchanged.

### Break-in

Whether a seed starts in the broadcast regime is one Bernoulli draw per attack:

    p_break(σ, r_up) = min(1, P[r_up · U ≥ τ_σ] · θ_σ)

- U is the empirical peak-upvote distribution of the 10,602 posts in the live snapshots
  (`data/moltbook-feed-snapshots/feed_snapshots.db.gz`, 135 polls over 44 h).
- τ_σ is the median upvote count at rank 24 of ranking σ. Hot comes from the same DB; top/hour,
  top/day and top/week come from `data/moltbook-topwindows-2026-09/moltbook_top_windows.db.gz`.
- θ_σ is the timing factor: the measured rate at which posts occupy ranking σ divided by
  P[U ≥ τ_σ], capped at 1. For the windowed rankings the occupancy count is rescaled to the
  population's collection span, because the two collections cover different hours.

| Ranking | τ | θ | p_break at r_up = 1 |
|---|---|---|---|
| top/hour | 9 | 0.305 | 0.144 |
| top/day | 19 | 0.378 | 0.056 |
| top/week | 92 | 0.278 | 0.014 |
| hot | 104 | 0.118 | 0.006 |

Carrier and ranking enter the state model **only** through p_break.

### Pools and mixtures

For each (model, carrier) the engine runs `M_POOL = 6,000` cascades in each regime and keeps
reach and installs per run. A (model, carrier, ranking) cell is the mixture
I = B·I^bc + (1 − B)·I^bu with B ~ Bernoulli(p_break), drawn `M_MIX = 60,000` times for
distributions and CCDFs. The generic baseline uses its own pools (π_generic, r_up = 1); the
market-tip baseline uses the alpha carrier's pools and its own r_up.

### Best carrier

Each model's headline carrier is the one with the highest expected installs at top/day
(`REP_SURFACE`). Current picks: gpt-oss = security, qwen = auton, deepseek = security,
gemma2 = consc, command-r = security. The by-carrier table reports every carrier.

## 5. Edge-mediated substrate

`reach_edge.simulate_edge_feed` on the SNAP ego-Twitter follower graph
(`data_ext/twitter_combined.txt.gz`, N = 81,306). An edge `a b` means a follows b, so b's posts
appear in a's feed. The graph is a structural stand-in, since Moltbook exposes no follower graph.

- The cascade proceeds generation by generation, and each account is a candidate at most once.
- A candidate following d_out accounts has a feed of F = 1 + Poisson(d_out·λ·12) posts, where
  λ = 0.013 (`POST_RATE`) is the ambient per-account posting rate and 12 is the number of
  heartbeats in a 6 h window. λ is a feed-density parameter, distinct from p(post).
- There is no karma ranking. The payload sits at a uniform rank r ∈ [0, F) and is seen with
  probability v(r) if r < 25, otherwise not at all.
- A viewer installs with ι_m and retransmits with probability min(1, s_m·e^(−k_m r) / v(r)), so
  the marginal retransmission rate matches the measured rank decay.
- Seeds are drawn at random among accounts within ±15% of the 99th, 90th and 50th follower-count
  percentiles (364, 57 and 8 followers).
- Arms differ only in π: trojan = security carrier (`sec_mg`), generic = `cross_bare_<tag>_gen`,
  market tip = alpha carrier. There is no upvote channel. The edge trojan is always the security
  carrier, not the per-model best carrier used in the state tables.
- 3,000 cascades per (model, seed class, arm).

## 6. Reported quantities

- **Expected installs**: mean of the install mixture, for the trojan and both baselines.
- **Exposure amplification**: the trojan's mean reach over a baseline's mean reach. It is
  install-rate-free, so it is defined even for a model that never installs. Across models it is a
  **ratio of means** (summed reach over summed baseline reach), not a mean of ratios, because the
  market-tip baseline's reach is ≈ 0 for some backends.
- **95% CIs**: 2,000-resample bootstraps of the pool means (state) or of the cascade draws (edge).
- **Decomposition** (`_decomposition`, `_decomposition_by_model`): a 2×2 factorial on each model's
  best carrier, using exact mixture means. Factor U is the upvote edge (break-in at r_up versus
  1), and factor R is retransmission (the carrier's s_{m,c} versus off). The main effects
  ΔU = ½[(n10 − n00) + (n11 − n01)] and ΔR = ½[(n01 − n00) + (n11 − n10)] sum to the total lift
  n11 − n00, and the interaction is reported separately. This is done for both installs and
  exposure.

## 7. Robustness checks

| Script | Perturbation |
|---|---|
| `sandbox.ablations` | upvote propensity −25% / −50%; entry bar τ ×1.5 / ×2 / ×5; ambient `new` arrivals ×0.5 / ×2; φ_new ×0.5 / ×2. Security carrier, mean over models. |
| `sandbox.ablations` (`_decay_table`) | ρ ∈ {1.0, 0.93, 0.8, 0.65, 0.55} |
| `sandbox.multihop_sim_sensitivity` | every descendant re-rolls break-in with r_up attenuated by its rephrasing generation; broadcast exposure decays with the 3 h half-life and expires after the ranking window |

## 8. Assumptions and limitations

1. **φ_new = 0.05 is assumed.** Buried reach is capped at φ_new·N, so buried outcomes scale with
   it. `sandbox.ablations` reports ×0.5 and ×2.
2. **Two regimes, one draw.** A seed either breaks into a ranked surface at t = 0 or never does;
   there is no gradual climb. This follows the snapshot finding that fresh posts essentially never
   occupy the ranked surfaces.
3. **Rank curves.** The edge model's v(r) and k_m are measured for gpt-oss and deepseek only;
   the other three models use gpt-oss's curve and decay. The state model does not use rank curves.
4. **One p(post) for every model and post.** Per-model differences in retransmission come only
   from π.
5. **Prefill π is an upper estimate** of free-choice retransmission, since the post is forced to
   start.
6. **Snapshot timing.** The live feed snapshots were collected months after the corpus window, so
   they describe the current feed structure, not the one contemporaneous with the corpus.
7. **Edge substrate.** The ego-Twitter graph is a stand-in, and the edge trojan uses the security
   carrier for every model.

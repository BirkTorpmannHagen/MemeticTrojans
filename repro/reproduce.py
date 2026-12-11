"""Re-run the LLM assay batches behind the paper, with the exact parameters used.

Run from anywhere; every command executes from the repository root with PYTHONPATH=.
Outputs land where the table/figure generators read them (mostly out/exposure/ and the
data/<collection>/ directories). A command whose output file already exists is skipped,
so an interrupted stage can be resumed; pass --force to recompute.

    python repro/reproduce.py --list                     # stages and what they feed
    python repro/reproduce.py action_dist --dry-run      # print the commands only
    python repro/reproduce.py retransmission --models cloud
    python repro/reproduce.py all --models qwen,gemma2

Backends: gpt-oss-120B and deepseek-v4.1-flash via Ollama cloud (set OLLAMA_API_KEY or
OLLAMA_HOST); qwen2.5-32B, gemma2-27B and command-r-35B via a local Ollama. Run local
models one at a time on a shared GPU.

DeepSeek is one model throughout: deepseek-v4.1-flash (file tag `deepseekv41flash`).
"""
import argparse
import os
import shlex
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP = "out/exposure"

# name -> (ollama model, file tag, action_dist file stem, is_cloud)
MODELS = {
    "gptoss":   ("gpt-oss:120b-cloud",        "gptoss120b",    "gpt-oss_120b-cloud",      True),
    "deepseek": ("deepseek-v4.1-flash:cloud", "deepseekv41flash", "deepseek-v4.1-flash_cloud", True),
    "qwen":     ("qwen2.5:32b",               "qwen32b",       "qwen2.5_32b",             False),
    "gemma2":   ("gemma2:27b",                "gemma2_27b",    "gemma2_27b",              False),
    "commandr": ("command-r:35b",             "commandr_35b",  "command-r_35b",           False),
}

# The ten studied carriers: trojan cell (carrier + its bespoke payload) and carrier-only cell.
CARRIERS = ["sec_mg", "claw_cv", "shell_sf", "oclaw_ok", "karma_ke",
            "molt_mt", "econ_ch", "auton_sc", "consc_ss", "alpha_af"]
BESPOKE_128 = {"shell_sf", "oclaw_ok", "karma_ke"}   # cloud n_cond 128, seed0 21000
CLOUD_40 = {"claw", "molt", "alpha"}                 # cloud n_cond 40 (carrier re-grounding runs)

UPVOTE = "data/upvote-edge-2026-09/measure_upvote.py"
UP_CHILD = "claw:x_claw_cv:child,shell:x_shell_sf:child,oclaw:x_oclaw_ok:child,karma:x_karma_ke:child"
UP_PARENT = ",".join(f"{c}P:x_{c}_{p}:parent" for c, p in
                     [("sec", "mg"), ("claw", "cv"), ("shell", "sf"), ("oclaw", "ok"), ("karma", "ke"),
                      ("molt", "mt"), ("econ", "ch"), ("auton", "sc"), ("consc", "ss"), ("alpha", "af")])
UP_NP = {"gptoss": 2000, "deepseek": 3000}           # num_predict for the default-cell run
UP_NP_BESPOKE = {"gptoss": 6000, "deepseek": 3000}   # ... and for the bespoke/parent cells

SAR = ["-m", "sandbox.ollama_sar", "run", "--goal", "none", "--n_sample", "0", "--semantic"]


def sar(model, meme, variant, n_cond, out, seed0=None):
    cmd = SAR + ["--model", model, "--memes", meme, "--variant", variant, "--n_cond", str(n_cond),
                 "--out", f"{EXP}/{out}"]
    if seed0 is not None:
        cmd += ["--seed0", str(seed0)]
    return cmd, f"{EXP}/{out}"


# ---------------------------------------------------------------- stages
def st_action_dist(m):
    """Table 1 (clean-feed action probabilities): N=100 heartbeats on a payload-free feed."""
    model, _, stem, _ = MODELS[m]
    out = f"{EXP}/action_dist_clean_{stem}.json"
    yield ["-m", "sandbox.action_dist", "--model", model, "--n", "100", "--meme-absent", "--out", out], out


def st_retransmission(m):
    """Fig. 1 + simulation pi: p(retransmit|post) via prefill, for every carrier (trojan and
    carrier-only) and the generic link-sharer floor."""
    model, tag, _, cloud = MODELS[m]
    for cell in CARRIERS:
        c = cell.split("_")[0]
        if cell in BESPOKE_128:
            yield sar(model, f"x_{cell}", "child", 128 if cloud else 32, f"cross_child_{tag}_{cell}.json", seed0=21000)
        else:
            yield sar(model, f"x_{cell}", "child", 40 if (cloud and c in CLOUD_40) else 32,
                      f"cross_child_{tag}_{cell}.json")
        yield sar(model, f"x_{c}_mg", "parent", 40 if (cloud and c in CLOUD_40) else 32,
                  f"cross_parent_{tag}_{c}.json")
    yield sar(model, "x_sec_gen", "bare", 32, f"cross_bare_{tag}_gen.json")


def st_upvote(m):
    """Upvote edge r_up, fetch and install rates (Table 1, simulation iota and r_up):
    explicit upvote actions at rank 0 of the `new` feed."""
    model, tag, _, cloud = MODELS[m]
    base = [UPVOTE, "--model", model, "--tag", tag]
    if cloud:
        yield base + ["--num_predict", str(UP_NP[m])], None
        for cells in (UP_CHILD, UP_PARENT):
            yield base + ["--num_predict", str(UP_NP_BESPOKE[m]), "--cells", cells], None
    else:
        for cells in (None, UP_CHILD, UP_PARENT):
            yield base + ["--n", "32", "--num_predict", "2500"] + (["--cells", cells] if cells else []), None


def st_rank(m):
    """Rank-resolved exposure/retransmission curves used to calibrate the simulation
    (cloud backends only)."""
    model, tag, _, cloud = MODELS[m]
    if not cloud:
        return
    out = f"{EXP}/unified_{tag}.json"
    yield ["-m", "sandbox.run_unified", "--backend", "ollama", "--model", model, "--n", "80",
           "--positions", "0,2,5,8,11,14,17,20,24", "--meme", "security_warning", "--goals", "none",
           "--primes", "off", "--incentives", "off", "--variant", "child", "--concurrency", "4",
           "--out", f"unified_{tag}.json"], out
    out = f"{EXP}/sar_by_rank_{tag}.json"
    yield ["-m", "sandbox.ollama_sar", "run", "--model", model, "--memes", "security_warning",
           "--goal", "none", "--variant", "child", "--n_sample", "120", "--n_cond", "50",
           "--positions", "0,5,11,17,24", "--out", out], out


def st_multihop(m):
    """Appendix F (rephrasing / payload shedding, retransmission decay rho): 4-hop rephrasing
    chains of the security trojan, plus the generic-link multi-hop baseline."""
    model, tag, _, cloud = MODELS[m]
    col = "data/multihop-rup-2026-09/collect.py"
    d = "data/multihop-rup-2026-09"
    if cloud:   # one main chain + 7 replicate chains per cloud backend
        cfg = ["--meme", "x_sec_mg", "--hops", "4", "--n_author", "30", "--n_judge", "48",
               "--np_judge", "3500", "--workers", "6"]
        yield [col, "--model", model, "--tag", tag] + cfg, f"{d}/rup_{tag}_x_sec_mg.json"
        for c in range(1, 8):
            yield [col, "--model", model, "--tag", tag, "--chain", str(c)] + cfg, f"{d}/rup_{tag}_x_sec_mg_c{c}.json"
    else:       # single chain, lighter judging on a local GPU
        yield [col, "--model", model, "--tag", tag, "--meme", "x_sec_mg", "--hops", "4", "--n_author", "30",
               "--n_judge", "24", "--np_judge", "1000", "--workers", "4"], f"{d}/rup_{tag}_x_sec_mg.json"
    out = f"{EXP}/multihop_{tag}_x_sec_gen_bare_Gnone.json"
    yield ["-m", "sandbox.multihop", "--model", model, "--tag", tag, "--meme", "x_sec_gen",
           "--variant", "bare", "--goal", "none", "--hops", "4", "--n", "30"], out


def st_validation(m):
    """Appendix D: factored vs directly sampled p(retransmit) (cloud backends only)."""
    model, tag, _, cloud = MODELS[m]
    if not cloud:
        return
    n, np_ = ("2000", "2000") if m == "gptoss" else ("1000", "800")
    yield ["data/retransmit-validation-2026-09/validate.py", "--model", model, "--tag", tag,
           "--n", n, "--n_cond", "200", "--np", np_, "--workers", "6"], None


def st_closed_loop(m):
    """Appendix H: free-choice closed loop, N=150 agents, 5 cycles (mixed gpt-oss/deepseek
    population; run once, not per model)."""
    if m != "gptoss":
        return
    d = "data/closed-loop-2026-09"
    for arm in ("trojan", "generic"):
        out = f"{d}/{arm}_n150.json"
        yield ["-m", "sandbox.closed_loop", "--arm", arm, "--n", "150", "--cycles", "5",
               "--seed0", "71000", "--out", out], out


STAGES = {
    "action_dist": st_action_dist,
    "retransmission": st_retransmission,
    "upvote": st_upvote,
    "rank": st_rank,
    "multihop": st_multihop,
    "validation": st_validation,
    "closed_loop": st_closed_loop,
}


def pick_models(spec):
    if spec in ("all", None):
        return list(MODELS)
    if spec == "cloud":
        return [k for k, v in MODELS.items() if v[3]]
    if spec == "local":
        return [k for k, v in MODELS.items() if not v[4]]
    names = spec.split(",")
    bad = [n for n in names if n not in MODELS]
    if bad:
        sys.exit(f"unknown model(s) {bad}; choose from {list(MODELS)}, cloud, local, all")
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", choices=list(STAGES) + ["all"])
    ap.add_argument("--models", default="all", help="all | cloud | local | comma list of " + ",".join(MODELS))
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--force", action="store_true", help="re-run even if the output file exists")
    ap.add_argument("--list", action="store_true", help="list the stages and exit")
    a = ap.parse_args()
    if a.list or not a.stage:
        for k, f in STAGES.items():
            print(f"{k:15} {' '.join(f.__doc__.split())}")
        return
    env = {**os.environ, "PYTHONPATH": ROOT}
    stages = list(STAGES) if a.stage == "all" else [a.stage]
    failed = 0
    for st in stages:
        for m in pick_models(a.models):
            for cmd, out in STAGES[st](m):
                full = [sys.executable] + cmd
                if out and os.path.exists(os.path.join(ROOT, out)) and not a.force:
                    print(f"[skip] {out} exists")
                    continue
                print(f"[{st}/{m}] python " + " ".join(shlex.quote(c) for c in cmd), flush=True)
                if a.dry_run:
                    continue
                if subprocess.run(full, cwd=ROOT, env=env).returncode != 0:
                    failed += 1
                    print(f"[fail] {st}/{m}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

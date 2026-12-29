"""
run_mdp.py
==========
Final study: solve the paper's problem with course DP only (no Q-learning).
    1. deterministic DP (needs the whole cycle)      -> lower benchmark
    2. MDP + value iteration (demand is random)      -> online policy, OUR ANSWER
    3. simple rules                                  -> no DP
Training cycles build the transition matrix; Cycle I and Cycle II are not used for it.  (The
drivetrain efficiency of the vehicle model was calibrated on the paper's US06 demand, Fig. 9a.)
Writes code/mdp_results.json (python3 run_mdp.py) - figures: plot_mdp.py.
The main model uses the paper's own gamma (0.99) and penalty (lambda = 10) and the
smallest state that contains the demand; every other variant is a sensitivity run.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "3")
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
from paper_data import TRAIN, TEST, cycle
from fchev_model import Params, metrics
from dp_solver import solve_dp, forward_simulate
from baselines import BASELINES
from mdp_solver import DemandChain, value_iteration, run_policy

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = {   # Tables 2 and 4: equivalent H2 [g], MSPV [kW^2], final SOC
    "Cycle I": {"DP": (215.408, 3.817, 0.659), "IQL": (223.415, 2.326, 0.602), "BC": (224.899, 8.750, 0.656), "FR": (242.275, 10.037, 0.685)},
    "Cycle II": {"DP": (705.027, 1.574, 0.652), "IQL": (721.353, 0.674, 0.605), "BC": (759.318, 4.009, 0.625), "FR": (816.145, 6.726, 0.669)}}
# name: options of solve_variant()
VARIANTS = {
    "main": {},
    "speed added to state": dict(use_speed=True),
    "gamma 0.95": dict(gamma=0.95), "gamma 0.98": dict(gamma=0.98), "gamma 0.995": dict(gamma=0.995),
    "gamma 0.999": dict(gamma=0.999), "gamma 0.9995": dict(gamma=0.9995),
    "lambda 3": dict(lam=3.0), "lambda 1": dict(lam=1.0), "lambda 0.3": dict(lam=0.3),
    "own statistics": dict(own=True),
    "own statistics, gamma 0.9995": dict(own=True, gamma=0.9995),
    "demand bins 2 kW": dict(dp=2.0), "demand bins 8 kW": dict(dp=8.0), "SOC grid 121": dict(n_soc=121),
}


def score(r, c, par):
    m = metrics(r["p_fc"], c["pd"], c["v"], par, r["soc"], r["p_bat"])
    out = {k: m[k] for k in ("final_soc", "soc_min", "soc_max", "h2_actual_g", "soc_correction_g", "h2_equiv_g",
                             "mspv_kw2", "eta_ge_50_pct", "eta_ge_50_on_pct", "dp_objective_J", "max_ramp_kw_per_s",
                             "pbat_max_kw", "distance_km", "fc_on_share_pct")}
    for k in ("unseen_pct", "violations"):
        if k in r:
            out[k] = r[k]
    return out


def solve_variant(name, own_cycle=None):
    o = VARIANTS[name]
    gamma = o.get("gamma", 0.99)
    par = replace(Params(), lam_soc=o.get("lam", 10.0))
    stats = [own_cycle] if own_cycle else TRAIN
    tr = [cycle(n) for n in stats]
    ch = DemandChain([(c["vt"], c["pd"]) for c in tr], o.get("use_speed", False), o.get("dp", 4.0))
    s = value_iteration(ch, par, gamma, n_soc=o.get("n_soc", 61), max_iter=30000)
    names = stats if own_cycle else TEST + TRAIN
    res, traj = {}, {}
    for n in names:
        c = cycle(n)
        t0 = time.perf_counter()
        r = run_policy(s, ch, c["vt"], c["pd"], par)
        ms = 1000 * (time.perf_counter() - t0) / len(c["pd"])
        res[n] = score(r, c, Params())          # always scored with the paper's lambda = 10
        res[n]["ms_per_decision"] = ms
        traj[n] = r
    if name == "main":                      # digitisation sensitivity of Cycle II
        for k in ("5-tap", "7-tap"):        # "none" has a false 170 kW spike: infeasible
            c = cycle("Cycle II", kernel=k)
            d = forward_simulate(solve_dp(c["pd"], par), c["pd"], par)
            res["Cycle II, kernel " + k] = {"MDP": score(run_policy(s, ch, c["vt"], c["pd"], par), c, par),
                                            "DP": score(d, c, par)}
        np.savez_compressed(os.path.join(HERE, "mdp_solution.npz"), V=s["V"], EV=s["EV"], soc=s["soc"], u=s["u"],
                            P=ch.P, counts=ch.counts, keys=ch.keys, p_rep=ch.p_rep, visits=ch.visits,
                            residuals=s["residuals"],
                            **{"%s_%s" % (n, k): traj[n][k] for n in TEST for k in ("p_fc", "p_bat", "soc")})
    info = {k: s[k] for k in ("iterations", "converged", "runtime_s", "n_states", "ramp_window", "tol")}
    info.update(bins=ch.n, samples=int(ch.visits.sum()), gamma=gamma, lam_soc=par.lam_soc)
    return name, {"info": info, "cycles": res}


def solve_reference(n):
    par, c = Params(), cycle(n)
    d = forward_simulate(solve_dp(c["pd"], par), c["pd"], par)
    out = {"DP": score(d, c, par)}
    for b, fn in BASELINES.items():
        try:
            out[b] = score(fn(c["pd"], par), c, par)
        except ValueError as e:
            out[b] = {"error": str(e)}
    out["steps"] = len(c["pd"])
    return n, out, d


def main():
    t0 = time.perf_counter()
    with ProcessPoolExecutor(4) as ex:
        jobs = [(v, n) for v, o in VARIANTS.items() for n in (TEST if o.get("own") else [None])]
        jobs.sort(key=lambda j: -VARIANTS[j[0]].get("gamma", 0.99))
        a = [ex.submit(solve_variant, *j) for j in jobs]
        b = [ex.submit(solve_reference, n) for n in TEST + TRAIN]
        variants = {v: {"cycles": {}} for v in VARIANTS}
        for f in a:
            v, r = f.result()
            variants[v]["cycles"].update(r["cycles"])
            if VARIANTS[v].get("own"):                # own-statistics variants solve one MDP per cycle
                variants[v].setdefault("info_by_cycle", {}).update({n: r["info"] for n in r["cycles"]})
            else:
                variants[v]["info"] = r["info"]
        refs = [f.result() for f in b]
    ref = {n: o for n, o, _ in refs}
    np.savez_compressed(os.path.join(HERE, "dp_trajectories.npz"),
                        **{"%s_%s" % (n, k): d[k] for n, _, d in refs for k in ("p_fc", "p_bat", "soc")})
    for v in variants.values():                       # % more hydrogen than our own DP
        for n, m in v["cycles"].items():
            if "MDP" in m:
                m["extra_vs_dp_pct"] = 100 * (m["MDP"]["h2_equiv_g"] / m["DP"]["h2_equiv_g"] - 1)
            else:
                m["extra_vs_dp_pct"] = 100 * (m["h2_equiv_g"] / ref[n]["DP"]["h2_equiv_g"] - 1)
    for n in ref:
        for b in list(BASELINES):
            if "h2_equiv_g" in ref[n][b]:
                ref[n][b]["extra_vs_dp_pct"] = 100 * (ref[n][b]["h2_equiv_g"] / ref[n]["DP"]["h2_equiv_g"] - 1)
    paper = {n: {k: {"h2_equiv_g": x[0], "mspv_kw2": x[1], "final_soc": x[2],
                     "extra_vs_dp_pct": 100 * (x[0] / PAPER[n]["DP"][0] - 1)} for k, x in d.items()} for n, d in PAPER.items()}
    R = {"train_samples": sum(ref[n]["steps"] for n in TRAIN), "paper_train_samples": 4866,
         "reference": ref, "variants": variants, "paper": paper, "wall_s": time.perf_counter() - t0}
    json.dump(R, open(os.path.join(HERE, "mdp_results.json"), "w"), indent=1)
    F = "  %-36s eq %7.1f  +%5.2f%%  MSPV %5.2f  SOC_f %.3f [%.2f, %.2f] eta50 %.1f"
    for n in TEST + TRAIN:
        print(n, ref[n]["steps"], "steps")
        for k, m in list(ref[n].items())[:-1] + [("MDP " + k, v["cycles"][n]) for k, v in variants.items() if n in v["cycles"]]:
            print(F % (k, m["h2_equiv_g"], m.get("extra_vs_dp_pct", 0), m["mspv_kw2"], m["final_soc"], m["soc_min"], m["soc_max"], m["eta_ge_50_pct"])
                  if "h2_equiv_g" in m else "  %s %s" % (k, m), "viol", m.get("violations", "-"), "unseen", round(m.get("unseen_pct", 0), 1))
    print({k: {n: m["extra_vs_dp_pct"] for n, m in v["cycles"].items() if "kernel" in n} for k, v in variants.items() if k == "main"})
    brief = lambda i: (i["bins"], i["iterations"], i["converged"], round(i["runtime_s"], 1))
    print({k: brief(v["info"]) if "info" in v else {n: brief(i) for n, i in v["info_by_cycle"].items()} for k, v in variants.items()}, "wall %.0f s" % R["wall_s"])


if __name__ == "__main__":
    main()

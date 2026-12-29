"""
run_all.py
==========
Runs the whole DP study and writes
    code/results.json, notes/dp_results.md, notes/toy_example.md, figures/*.png
Deterministic (no random numbers); only the measured runtimes change between runs.

Usage:  python3 run_all.py
"""
import json
import os
import re
import time
from dataclasses import asdict, replace

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fchev_model as fm
from fchev_model import Params, load_cycle, power_demand, metrics, energy_balance, fc_eff, fc_mdot
from dp_solver import solve_dp, forward_simulate, brute_force, make_grids
from baselines import BASELINES
import toy_example
import calibrate_demand

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
FIG = os.path.join(ROOT, "figures")
NOTES = os.path.join(ROOT, "notes")
os.makedirs(FIG, exist_ok=True)
os.makedirs(NOTES, exist_ok=True)

CYCLES = ["US06", "UDDS", "HWFET"]
PAPER_US06_IQL = {"final_soc": 0.602, "h2_actual_g": 215.272, "soc_correction_g": 8.143, "h2_equiv_g": 223.415}
STRATS = ["DP", "Rule-based", "Load-following", "Thermostat"]
COL = {"DP": "#1f4e9c", "Rule-based": "#e07b00", "Load-following": "#2e8b57",
       "Thermostat": "#8e44ad", "dem": "#7f8c8d", "bat": "#c0392b"}
N_SOC, N_PFC = 101, 101

PAPER_US06_DP = {"final_soc": 0.659, "h2_actual_g": 215.408, "soc_correction_g": 0.0,
                 "h2_equiv_g": 215.408, "mspv_kw2": 3.817, "eta_ge_50_pct": 45.32,
                 "eta_ge_30_pct": 100.0, "eta_ge_10_pct": 100.0}
PAPER_US06_FR = {"final_soc": 0.685, "h2_actual_g": 245.891, "soc_correction_g": -3.616,
                 "h2_equiv_g": 242.275, "rel_fuel_economy_pct": 88.91, "mspv_kw2": 10.037,
                 "eta_ge_50_pct": 33.62}

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e3e6ea", "grid.linewidth": 0.8, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.axisbelow": True, "savefig.facecolor": "white", "lines.linewidth": 1.8,
})



def _us06_trimmed_h2():
    """Equivalent H2 of the DP on US06 without the first 3 s and the last 1 s (596 stages)."""
    from fchev_model import fc_mdot, soc_correction
    par = Params()
    _, v = load_cycle("US06")
    pd = power_demand(v, par)["p_dem"][3:-1]
    f = forward_simulate(solve_dp(pd, par), pd, par)
    return float(fc_mdot(f["p_fc"], par).sum() * par.dt) + soc_correction(float(f["soc"][-1]), par)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, facecolor="white")
    plt.close(fig)


def run_dp(p_dem, v, par, n_soc=N_SOC, n_pfc=N_PFC, keep=False, free_p0=False):
    sol = solve_dp(p_dem, par, n_soc, n_pfc)
    p0 = None
    if free_p0:
        j0 = [np.interp(par.soc0, sol["soc_grid"], sol["J"][0][:, k]) for k in range(n_pfc)]
        p0 = float(sol["pfc_grid"][int(np.argmin(j0))])
        par = replace(par, pfc_prev0=p0)
    t0 = time.perf_counter()
    fw = forward_simulate(sol, p_dem, par)
    t_fw = time.perf_counter() - t0
    m = metrics(fw["p_fc"], p_dem, v, par, fw["soc"], fw["p_bat"])
    m["runtime_backward_s"] = sol["runtime_s"]
    m["runtime_forward_s"] = t_fw
    if free_p0:
        m["pfc_prev0_kw"] = p0
    info = {k: sol[k] for k in ("ramp_window", "n_stages", "n_states", "evals_full",
                                "evals_ramp_pruned", "evals_computed", "actions_per_state_max",
                                "feasible_q_entries")}
    info["n_soc"], info["n_pfc"] = n_soc, n_pfc
    info["pfc_step_kw"] = float(sol["pfc_grid"][1] - sol["pfc_grid"][0])
    info["soc_step"] = float(sol["soc_grid"][1] - sol["soc_grid"][0])
    info["effective_ramp_kw_per_s"] = info["ramp_window"] * info["pfc_step_kw"] / par.dt
    info["runtime_backward_s"] = sol["runtime_s"]
    info["runtime_forward_s"] = t_fw
    return (sol if keep else None), fw, m, info


def main():
    t_start = time.perf_counter()
    par = Params()
    R = {"meta": {"params": asdict(par), "n_soc": N_SOC, "n_pfc": N_PFC,
                  "fc_mdot_poly_c0_to_c4": [float(c) for c in fm._FC_POLY[::-1]]},
         "cycles": {}, "paper_us06_dp": PAPER_US06_DP, "paper_us06_fr": PAPER_US06_FR,
         "paper_us06_iql": PAPER_US06_IQL}
    _pp = np.linspace(0.05, 60, 12000)
    R["meta"]["pfc_eta50_upper_kw"] = float(_pp[fc_eff(_pp, par) >= 0.5].max())
    R["meta"]["pfc_eta50_lower_kw"] = float(_pp[fc_eff(_pp, par) >= 0.5].min())
    R["meta"]["eq24_at_0602_g"] = float(fm.soc_correction(0.602, par))
    R["meta"]["eq24_at_0685_g"] = float(fm.soc_correction(0.685, par))
    R["calibration"] = calibrate_demand.summary()
    cal = R["calibration"]
    print("[calibration] Fig. 9a demand trace: eta_m %.3f, eta_regen %.3f, rms %.2f kW (central difference); "
          "interval difference rms %.2f kW; textbook 0.92 rms %.2f kW" % (
              cal["fit_central"]["eta_m"], cal["fit_central"]["eta_regen"], cal["fit_central"]["rms_kw"],
              cal["fit_interval"]["rms_kw"], cal["textbook_092"]["rms_kw"]))
    # the adopted parameters must be the (rounded) least-squares fit, nothing else
    assert abs(par.eta_m - cal["fit_central"]["eta_m"]) < 0.005 and abs(par.eta_regen - cal["fit_central"]["eta_regen"]) < 0.01
    data, traj, sols = {}, {}, {}

    # ------------------------------------------------------------------ main runs
    for cyc in CYCLES:
        t, v = load_cycle(cyc)
        d = power_demand(v, par)
        data[cyc] = (t, v, d)
        pd = d["p_dem"]
        sol, fw, m, info = run_dp(pd, v, par, keep=True)
        sols[cyc] = sol
        traj[cyc] = {"DP": fw}
        strat = {"DP": m}
        for nm, fn in BASELINES.items():
            r = fn(pd, par)
            traj[cyc][nm] = r
            strat[nm] = metrics(r["p_fc"], pd, v, par, r["soc"], r["p_bat"])
            strat[nm]["regen_curtailed_kj"] = float(np.sum(r["p_bat"] - (pd - par.eta_dc * r["p_fc"])) * par.dt)
        for nm in strat:
            strat[nm]["rel_fuel_economy_pct"] = 100.0 * strat["DP"]["h2_equiv_g"] / strat[nm]["h2_equiv_g"]
            strat[nm]["extra_h2_vs_dp_pct"] = 100.0 * (strat[nm]["h2_equiv_g"] / strat["DP"]["h2_equiv_g"] - 1.0)
        eb = energy_balance(fw["p_fc"], pd, fw["soc"], fw["p_bat"], par)
        sat = int(np.sum((fw["soc"][1:] >= par.soc_max - 1e-9) & (fw["p_bat"] < 0)))
        checks = {
            "max_ramp_kw_per_s": m["max_ramp_kw_per_s"], "ramp_ok": bool(m["max_ramp_kw_per_s"] <= par.ramp + 1e-9),
            "soc_min": m["soc_min"], "soc_max": m["soc_max"],
            "soc_ok": bool(m["soc_min"] >= par.soc_min - 1e-9 and m["soc_max"] <= par.soc_max + 1e-9),
            "pbat_min_kw": m["pbat_min_kw"], "pbat_max_kw": m["pbat_max_kw"],
            "pbat_ok": bool(m["pbat_min_kw"] >= par.pbat_min - 1e-9 and m["pbat_max_kw"] <= par.pbat_max + 1e-9),
            "pfc_ok": bool(m["pfc_min_kw"] >= -1e-9 and m["pfc_max_kw"] <= par.pfc_max + 1e-9),
            "soc_saturation_steps": sat,
            "energy_balance": eb,
            "energy_ok": bool(eb["bus_balance_max_residual_kw"] < 1e-9 and abs(eb["battery_residual_kj"]) < 1e-6
                              and abs(eb["e_demand_kj"] - eb["e_fc_bus_kj"] - eb["e_bat_terminal_kj"]) < 1e-6),
            "dp_best_equiv_h2": bool(all(strat["DP"]["h2_equiv_g"] <= strat[s]["h2_equiv_g"] for s in strat)),
            "dp_best_objective_J": bool(all(strat["DP"]["dp_objective_J"] <= strat[s]["dp_objective_J"] + 1e-9 for s in strat)),
            "J0_table_g": float(np.interp(par.soc0, sol["soc_grid"], sol["J"][0][:, 0])),
        }
        base_ok = {}
        for nm in BASELINES:
            b = strat[nm]
            base_ok[nm] = bool(b["max_ramp_kw_per_s"] <= par.ramp + 1e-9 and b["soc_min"] >= par.soc_min - 1e-9
                               and b["soc_max"] <= par.soc_max + 1e-9 and b["pbat_min_kw"] >= par.pbat_min - 1e-9
                               and b["pbat_max_kw"] <= par.pbat_max + 1e-9)
        checks["baselines_constraints_ok"] = base_ok
        R["cycles"][cyc] = {
            "info": {"n_steps": int(len(pd)), "duration_s": float(t[-1] - t[0]),
                     "distance_km": strat["DP"]["distance_km"],
                     "v_max_kmh": float(v.max() * 3.6), "v_mean_kmh": float(0.5 * (v[1:] + v[:-1]).mean() * 3.6),
                     "p_dem_max_kw": float(pd.max()), "p_dem_min_kw": float(pd.min()),
                     "p_dem_mean_kw": float(pd.mean()),
                     "p_dem_raw_min_kw": float(d["p_dem_raw"].min()),
                     "regen_clipped_steps": int((d["p_dem_raw"] < par.pbat_min).sum()),
                     "e_traction_kj": float(np.sum(np.maximum(pd, 0)) * par.dt), "e_regen_kj": float(np.sum(np.minimum(pd, 0)) * par.dt)},
            "dp": info, "strategies": strat, "checks": checks}
        print("[%s] DP: eqH2 %.2f g  final SOC %.3f  MSPV %.2f  backward %.2fs | %s" % (
            cyc, m["h2_equiv_g"], m["final_soc"], m["mspv_kw2"], info["runtime_backward_s"],
            ", ".join("%s %.2f" % (s, strat[s]["h2_equiv_g"]) for s in BASELINES)))
        print("    constraints: max ramp %.2f kW/s, SOC [%.3f, %.3f], P_bat [%.1f, %.1f] kW, bus residual %.1e kW" % (
            m["max_ramp_kw_per_s"], m["soc_min"], m["soc_max"], m["pbat_min_kw"], m["pbat_max_kw"],
            eb["bus_balance_max_residual_kw"]))

    t_us, v_us, d_us = data["US06"]
    pd_us = d_us["p_dem"]

    # ------------------------------------------------------------------ grid sensitivity (US06)
    grid = []
    for ns in (26, 51, 101, 201, 401):
        _, _, m, info = run_dp(pd_us, v_us, par, n_soc=ns, n_pfc=N_PFC)
        grid.append({"vary": "n_soc", "n_soc": ns, "n_pfc": N_PFC, "h2_equiv_g": m["h2_equiv_g"],
                     "h2_actual_g": m["h2_actual_g"], "final_soc": m["final_soc"], "dp_objective_J": m["dp_objective_J"],
                     "runtime_s": info["runtime_backward_s"] + info["runtime_forward_s"],
                     "evals_full": info["evals_full"], "effective_ramp_kw_per_s": info["effective_ramp_kw_per_s"]})
    for npf in (16, 31, 61, 121, 241):       # these give ramp windows of exactly 4 kW/s
        _, _, m, info = run_dp(pd_us, v_us, par, n_soc=N_SOC, n_pfc=npf)
        grid.append({"vary": "n_pfc", "n_soc": N_SOC, "n_pfc": npf, "h2_equiv_g": m["h2_equiv_g"],
                     "h2_actual_g": m["h2_actual_g"], "final_soc": m["final_soc"], "dp_objective_J": m["dp_objective_J"],
                     "runtime_s": info["runtime_backward_s"] + info["runtime_forward_s"],
                     "evals_full": info["evals_full"], "effective_ramp_kw_per_s": info["effective_ramp_kw_per_s"]})
    R["grid_sensitivity_us06"] = grid

    # ------------------------------------------------------------------ ramp sensitivity (US06)
    # 121 power points -> 0.5 kW step, so every ramp limit below is met exactly.
    ramp = []
    ramp_traj = {}
    for rr in (1.0, 2.0, 4.0, 8.0, 60.0):
        p2 = replace(par, ramp=rr)
        _, fw, m, info = run_dp(pd_us, v_us, p2, n_soc=N_SOC, n_pfc=121)
        ramp_traj[rr] = fw
        ramp.append({"ramp_kw_per_s": rr, "h2_equiv_g": m["h2_equiv_g"], "h2_actual_g": m["h2_actual_g"],
                     "final_soc": m["final_soc"], "mspv_kw2": m["mspv_kw2"], "dp_objective_J": m["dp_objective_J"],
                     "eta_ge_50_pct": m["eta_ge_50_pct"], "max_ramp_kw_per_s": m["max_ramp_kw_per_s"],
                     "actions_per_state_max": info["actions_per_state_max"],
                     "evals_ramp_pruned": info["evals_ramp_pruned"], "evals_full": info["evals_full"]})
    R["ramp_sensitivity_us06"] = ramp

    # ------------------------------------------------------------------ model-assumption sensitivity (US06)
    variants = [
        ("Baseline (drivetrain calibrated on Fig. 9a)", par),
        ("FC idles at 0 kW (mdot(0)=0.0123 g/s, never shut down)", replace(par, fc_zero_mode="idle")),
        ("Traction efficiency eta_m 0.70 instead of 0.725", replace(par, eta_m=0.70)),
        ("Traction efficiency eta_m 0.75 instead of 0.725", replace(par, eta_m=0.75)),
        ("Regeneration factor 0.30 instead of 0.42", replace(par, eta_regen=0.30)),
        ("Regeneration factor 0.55 instead of 0.42", replace(par, eta_regen=0.55)),
        ("No regenerative braking", replace(par, eta_regen=0.0)),
        ("DC/DC efficiency 0.90 instead of 0.95", replace(par, eta_dc=0.90)),
        ("DC/DC efficiency 1.00 instead of 0.95", replace(par, eta_dc=1.00)),
        ("No running SOC penalty (lambda_soc = 0)", replace(par, lam_soc=0.0)),
        ("Free initial fuel-cell power (best P_fc,-1)", par),
        ("Interval-difference acceleration (same efficiencies)", replace(par, accel_mode="interval")),
        ("UNCALIBRATED first guess: eta_m = 0.92 both directions, interval difference",
         replace(par, eta_m=0.92, eta_regen=None, accel_mode="interval")),
    ]
    ms = []
    for name, p2 in variants:
        free = name.startswith("Free initial")
        pdv = power_demand(v_us, p2)["p_dem"]
        _, _, m, _ = run_dp(pdv, v_us, p2, free_p0=free)
        ms.append({"variant": name, "p_dem_mean_kw": float(pdv.mean()), "h2_actual_g": m["h2_actual_g"],
                   "h2_equiv_g": m["h2_equiv_g"], "final_soc": m["final_soc"], "soc_min": m["soc_min"],
                   "mspv_kw2": m["mspv_kw2"], "eta_ge_50_pct": m["eta_ge_50_pct"],
                   "eta_ge_30_pct": m["eta_ge_30_pct"], "fc_on_share_pct": m["fc_on_share_pct"],
                   "pfc_mean_kw": m["pfc_mean_kw"], "p_dem_max_kw": float(pdv.max()), "p_dem_min_kw": float(pdv.min())})
    R["model_sensitivity_us06"] = ms

    # ------------------------------------------------------------------ brute-force check of the DP code
    # 6 stages of real US06 demand, 5 power levels (0,15,...,60 kW), ramp 15 kW/s:
    # 5^6 = 15625 sequences are enumerated with the exact (continuous-SOC) model.
    # The SOC weights are raised for this test only, so that the optimum is a
    # non-trivial sequence (with the paper's weights the best 6-second plan is
    # simply "fuel cell off", which would not exercise the recursion).
    seg = slice(49, 55)
    p_bf = replace(par, ramp=15.0, lam_soc=2000.0, lam_term=2.0e5, lam_low=2.0e5)
    sol_bf = solve_dp(pd_us[seg], p_bf, n_soc=2001, n_pfc=5)
    fw_bf = forward_simulate(sol_bf, pd_us[seg], p_bf)
    j_dp = float(np.sum(fm.stage_cost(fw_bf["soc"][:-1], fw_bf["p_fc"], p_bf)) + fm.terminal_cost(fw_bf["soc"][-1], p_bf))
    j_bf, seq_bf, n_seq = brute_force(pd_us[seg], p_bf, sol_bf["soc_grid"], sol_bf["pfc_grid"], par.soc0, 0.0)
    R["brute_force_check"] = {
        "p_dem_kw": [float(x) for x in pd_us[seg]], "n_stages": 6, "n_actions": 5, "sequences_enumerated": n_seq,
        "J_brute_force": j_bf, "J_dp_forward": j_dp, "J_dp_table": float(np.interp(par.soc0, sol_bf["soc_grid"], sol_bf["J"][0][:, 0])),
        "seq_brute_force_kw": [float(x) for x in seq_bf], "seq_dp_kw": [float(x) for x in fw_bf["p_fc"]],
        "match": bool(abs(j_bf - j_dp) < 1e-6 and np.allclose(seq_bf, fw_bf["p_fc"])),
        "nontrivial": bool(len(set(seq_bf)) >= 3)}
    assert R["brute_force_check"]["nontrivial"]
    print("[brute force] %d sequences: J*=%.6f  DP forward J=%.6f  DP table J0=%.6f  match=%s" % (
        n_seq, j_bf, j_dp, R["brute_force_check"]["J_dp_table"], R["brute_force_check"]["match"]))

    # ------------------------------------------------------------------ toy example
    R["toy_example"] = toy_example.main()

    # ------------------------------------------------------------------ curse of dimensionality numbers
    us = R["cycles"]["US06"]["dp"]
    R["curse_of_dimensionality"] = {
        "states_per_stage": us["n_states"], "actions_per_state_full": N_PFC,
        "actions_per_state_with_ramp": us["actions_per_state_max"],
        "stages_us06": us["n_stages"], "evals_full_us06": us["evals_full"],
        "evals_ramp_pruned_us06": us["evals_ramp_pruned"],
        "pruned_share_pct": 100.0 * us["evals_ramp_pruned"] / us["evals_full"],
        "evals_computed_factorised_us06": us["evals_computed"],
        "log10_enumeration_sequences_us06": us["n_stages"] * float(np.log10(N_PFC)),
        "evals_full_all_cycles": {c: R["cycles"][c]["dp"]["evals_full"] for c in CYCLES},
        "if_one_more_state_with_101_points_us06": us["evals_full"] * 101,
    }

    # ------------------------------------------------------------------ figures
    make_figures(par, data, traj, sols, R, ramp_traj)

    # ------------------------------------------------------------------ self checks summary
    R["self_checks"] = {
        "i_brute_force_small_instance": R["brute_force_check"]["match"],
        "i_toy_brute_force": bool(R["toy_example"]["dp_cost"] == R["toy_example"]["brute_force_cost"]),
        "ii_dp_constraints_all_cycles": bool(all(R["cycles"][c]["checks"][k] for c in CYCLES
                                               for k in ("ramp_ok", "soc_ok", "pbat_ok", "pfc_ok"))),
        "ii_baseline_constraints_all_cycles": bool(all(all(R["cycles"][c]["checks"]["baselines_constraints_ok"].values())
                                                     for c in CYCLES)),
        "iii_energy_balance_all_cycles": bool(all(R["cycles"][c]["checks"]["energy_ok"] for c in CYCLES)),
        "iv_dp_equiv_h2_le_every_baseline": bool(all(R["cycles"][c]["checks"]["dp_best_equiv_h2"] for c in CYCLES)),
        "iv_dp_objective_le_every_baseline": bool(all(R["cycles"][c]["checks"]["dp_best_objective_J"] for c in CYCLES)),
    }
    R["meta"]["total_runtime_s"] = time.perf_counter() - t_start

    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    write_markdown(R)
    ok_v, n_v = verify_markdown()
    R["self_checks"]["v_markdown_equals_json"] = ok_v
    R["self_checks"]["v_numbers_compared"] = n_v
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(R, fh, indent=1)
    write_markdown(R)
    ok_v2, _ = verify_markdown()
    print("SELF CHECKS:")
    for k, val in R["self_checks"].items():
        print("   %-40s %s" % (k, val))
    assert ok_v and ok_v2
    assert all(v for k, v in R["self_checks"].items() if isinstance(v, bool)), "a self-check failed"
    print("total runtime %.1f s" % (time.perf_counter() - t_start))


# ============================================================================ figures
def make_calibration_figure(par, data, R):
    """Digitised P_dem of the paper's Fig. 9a against our demand model."""
    cal = R["calibration"]
    tc, pc = calibrate_demand.load_points()
    _, v, d = data["US06"]
    lag = cal["adopted"]["lag_s"]
    t_mod = np.arange(len(d["p_dem"])) - lag                 # our step t on the paper's time axis
    p_old = power_demand(v, replace(par, eta_m=0.92, eta_regen=None, accel_mode="interval"))["p_dem"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), dpi=200)
    for ax, (lo, hi) in zip(axes, ((0, 300), (300, 600))):
        ax.plot(t_mod + 0.5, p_old, color="#9aa3ad", lw=1.1, label="First guess 0.92 / 0.92 (rms %.1f kW)" % cal["textbook_092"]["rms_kw"])
        ax.plot(t_mod, d["p_dem"], color=COL["DP"], lw=1.5,
                label="Calibrated %.3f / %.2f (rms %.1f kW)" % (par.eta_m, par.eta_regen, cal["adopted"]["rms_kw"]))
        ax.plot(tc, pc, "o", ms=2.2, color="#e07b00", label="Paper Fig. 9a, digitised", zorder=5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-70, 140)
        ax.set_yticks([-50, 0, 50, 100])
        ax.set_ylabel("$P_{dem}$ (kW)")
    axes[1].set_xlabel("Time on the paper's axis (s)")
    fig.suptitle("Calibrating the drivetrain (traction efficiency / regen factor) on the paper's US06 demand", fontsize=14, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=11.5, frameon=False, bbox_to_anchor=(0.5, 0.945),
               markerscale=2.5, columnspacing=1.6, handlelength=1.8)
    save(fig, "fig_demand_calibration.png")


def make_figures(par, data, traj, sols, R, ramp_traj):
    make_calibration_figure(par, data, R)
    # ---- fig_cycles
    fig, axes = plt.subplots(3, 1, figsize=(10, 5.8), dpi=200)
    for ax, cyc in zip(axes, CYCLES):
        t, v, _ = data[cyc]
        info = R["cycles"][cyc]["info"]
        ax.plot(t, v * 3.6, color=COL["DP"], lw=1.4)
        ax.fill_between(t, 0, v * 3.6, color=COL["DP"], alpha=0.12)
        ax.set_xlim(0, 1400)
        ax.set_ylim(0, 140)
        ax.set_yticks([0, 50, 100])
        ax.text(0.995, 0.93, "%s: %d s, %.1f km, mean %.0f km/h, max %.0f km/h" % (
            cyc, info["duration_s"], info["distance_km"], info["v_mean_kmh"], info["v_max_kmh"]),
            transform=ax.transAxes, ha="right", va="top", fontsize=13,
            bbox=dict(fc="white", ec="#c9ced6", boxstyle="round,pad=0.3"))
        if ax is not axes[-1]:
            ax.set_xticklabels([])
    axes[1].set_ylabel("Speed (km/h)")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Real EPA dynamometer driving schedules used as DP input", fontsize=15, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig_cycles.png")

    # ---- fig_power_demand_us06
    t, v, d = data["US06"]
    pd = d["p_dem"]
    tt = t[:-1]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1, 1.5]})
    axes[0].plot(t, v * 3.6, color="#34495e")
    axes[0].set_ylabel("Speed (km/h)")
    axes[1].fill_between(tt, 0, np.maximum(pd, 0), color="#e07b00", alpha=0.55, lw=0, label="Traction (battery + fuel cell must supply)")
    axes[1].fill_between(tt, 0, np.minimum(pd, 0), color="#2e8b57", alpha=0.6, lw=0, label="Regenerative braking (charges battery)")
    axes[1].axhline(par.pfc_max * par.eta_dc, color=COL["DP"], ls="--", lw=1.4)
    axes[1].text(382, par.pfc_max * par.eta_dc + 4, "fuel cell max on DC bus (57 kW)", color=COL["DP"], fontsize=12)
    axes[1].set_ylabel("DC-bus demand $P_{dem}$ (kW)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_xlim(0, 600)
    axes[1].set_ylim(-40, 140)
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.30, 1.0), ncol=1, frameon=True, fontsize=12)
    axes[0].set_title("US06: speed and computed power demand (peak %.0f kW, mean %.1f kW, min %.0f kW)" % (
        pd.max(), pd.mean(), pd.min()))
    fig.tight_layout()
    save(fig, "fig_power_demand_us06.png")

    # ---- fig_fc_curves
    pp = np.linspace(0, 60, 601)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    ax2 = ax.twinx()
    ax.plot(pp[1:], fc_eff(pp[1:], par), color=COL["DP"], lw=2.4, label="Efficiency (fitted model)")
    ax.plot(fm.FC_EFF_KNOTS_P, fm.FC_EFF_KNOTS_ETA, "o", ms=4.5, mfc="white", mec=COL["DP"], label="Digitised from paper Fig. 3")
    ax2.plot(pp[1:], np.polyval(fm._FC_POLY, pp[1:]), color=COL["bat"], lw=2.4, label="H$_2$ rate (model)")
    ax2.plot(fm.FC_H2_CHECK_P, fm.FC_H2_CHECK_MDOT, "s", ms=5, mfc="white", mec=COL["bat"], label="Digitised H$_2$ rate (cross-check)")
    ipk = int(np.argmax(fc_eff(pp[1:], par))) + 1
    ax.annotate("peak %.3f at %.1f kW" % (fc_eff(pp[ipk], par), pp[ipk]), xy=(pp[ipk], fc_eff(pp[ipk], par)),
                xytext=(17, 0.585), fontsize=13, arrowprops=dict(arrowstyle="->", color="#333333"))
    lo50 = pp[1:][fc_eff(pp[1:], par) >= 0.5]
    ax.axvspan(lo50.min(), lo50.max(), color=COL["DP"], alpha=0.07)
    ax.text((lo50.min() + lo50.max()) / 2, 0.20, "efficiency $\\geq$ 0.5\n(%.1f-%.1f kW)" % (R["meta"]["pfc_eta50_lower_kw"], R["meta"]["pfc_eta50_upper_kw"]),
            ha="center", fontsize=12, color=COL["DP"])
    ax.set_xlabel("Fuel cell net power $P_{fc}$ (kW)")
    ax.set_ylabel("Efficiency", color=COL["DP"])
    ax2.set_ylabel("H$_2$ consumption rate (g/s)", color=COL["bat"])
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 0.65)
    ax2.set_ylim(0, 2.0)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=12, framealpha=0.95)
    ax.set_title("Assumed fuel cell model (digitised from Fig. 3 of the paper, LHV = 120 MJ/kg)")
    fig.tight_layout()
    save(fig, "fig_fc_curves.png")

    # ---- fig_battery_curves
    ss = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    ax2 = ax.twinx()
    ax.plot(ss, np.interp(ss, fm.BAT_SOC_KNOTS, fm.BAT_RCHG_KNOTS), color=COL["DP"], lw=2.2, label="Charging resistance")
    ax.plot(ss, np.interp(ss, fm.BAT_SOC_KNOTS, fm.BAT_RDIS_KNOTS), color=COL["DP"], lw=2.2, ls="--", label="Discharging resistance")
    ax2.plot(ss, fm.bat_voc(ss), color=COL["bat"], lw=2.2, label="Open-circuit voltage")
    ax.axvspan(par.soc_min, par.soc_max, color="#2e8b57", alpha=0.08)
    ax.text(0.47, 0.83, "allowed SOC window 0.30-0.90", ha="center", color="#2e8b57", fontsize=12)
    ax.axvline(par.soc_ref, color="#2e8b57", ls=":", lw=1.6)
    ax.text(par.soc_ref + 0.01, 0.74, "SOC$_{ref}$ = 0.65", color="#2e8b57", fontsize=12)
    ax.set_xlabel("State of charge (SOC)")
    ax.set_ylabel("Internal resistance R ($\\Omega$)", color=COL["DP"])
    ax2.set_ylabel("Open-circuit voltage $V_{oc}$ (V)", color=COL["bat"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 0.9)
    ax2.set_ylim(300, 400)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=12, bbox_to_anchor=(0.2, 0.84))
    ax.set_title("Assumed battery pack model (digitised from Fig. 4 of the paper, 6 Ah)")
    fig.tight_layout()
    save(fig, "fig_battery_curves.png")

    # ---- fig_dp_us06 (3 stacked panels, like the paper's Fig. 9)
    tr = traj["US06"]
    S = R["cycles"]["US06"]["strategies"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.2), dpi=200, sharex=True, gridspec_kw={"height_ratios": [1.25, 1, 1]})
    ax = axes[0]
    ax.plot(tt, pd, color=COL["dem"], lw=1.2, ls=":", label="$P_{dem}$")
    ax.plot(tt, tr["DP"]["p_bat"], color=COL["bat"], lw=1.0, alpha=0.85, label="$P_{bat}$ (DP)")
    ax.plot(tt, tr["DP"]["p_fc"], color=COL["DP"], lw=2.0, label="$P_{fc}$ (DP)")
    ax.set_ylabel("Power (kW)")
    ax.set_ylim(-60, 150)
    ax.legend(loc="upper center", ncol=3, fontsize=12, frameon=True)
    ax.set_title("(a) DP power split on US06: fuel cell stays smooth, battery takes the transients", fontsize=14)
    ax = axes[1]
    for nm in ("Load-following", "Thermostat", "Rule-based", "DP"):
        ax.plot(tt, tr[nm]["p_fc"], color=COL[nm], lw=2.0 if nm == "DP" else 1.1,
                alpha=1.0 if nm == "DP" else 0.85, label=nm, zorder=5 if nm == "DP" else 2)
    ax.set_ylabel("$P_{fc}$ (kW)")
    ax.set_ylim(0, 78)
    ax.set_yticks([0, 20, 40, 60])
    ax.legend(loc="upper center", ncol=4, fontsize=12, frameon=True)
    ax.set_title("(b) Fuel cell power: DP vs causal baselines", fontsize=14)
    ax = axes[2]
    for nm in ("Load-following", "Thermostat", "Rule-based", "DP"):
        ax.plot(t, tr[nm]["soc"], color=COL[nm], lw=2.0 if nm == "DP" else 1.3, label="%s (end %.3f)" % (nm, S[nm]["final_soc"]),
                zorder=5 if nm == "DP" else 2)
    ax.axhline(par.soc_ref, color="#333333", ls="--", lw=1.0)
    ax.set_ylabel("SOC")
    ax.set_xlabel("Time (s)")
    ax.set_xlim(0, 600)
    soc_lo = min(tr[nm]["soc"].min() for nm in STRATS)
    ax.set_ylim(np.floor(soc_lo * 20) / 20 - 0.0001, 1.0)
    ax.legend(loc="upper left", ncol=2, fontsize=11.5, frameon=True)
    ax.set_title("(c) Battery SOC (dashed: SOC$_{ref}$ = 0.65)", fontsize=14)
    fig.tight_layout()
    save(fig, "fig_dp_us06.png")

    # ---- fig_cost_to_go
    sol = sols["US06"]
    J = sol["J"].astype(float)
    Jm = J.min(axis=2)                                   # minimised over P_fc,prev -> (N+1, n_soc)
    Jm_plot = np.where(Jm < 1.0e3, Jm, np.nan)   # hide infeasible / boundary-penalised states
    sg = sol["soc_grid"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), dpi=200, gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    ax.grid(False)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d9d9d9")
    im = ax.imshow(Jm_plot.T, origin="lower", aspect="auto", cmap=cmap,
                   extent=[0, len(pd), sg[0] - 0.003, sg[-1] + 0.003], vmin=0, vmax=400)
    cs = ax.contour(np.arange(len(pd) + 1), sg, Jm_plot.T, levels=[50, 100, 150, 200, 250, 300], colors="white", linewidths=0.7, alpha=0.8)
    ax.clabel(cs, fmt="%d g", fontsize=10)
    ax.plot(t, tr["DP"]["soc"], color="#ff4d4d", lw=2.2, label="Near-optimal SOC path (forward pass)")
    ax.axhline(par.soc_ref, color="white", ls="--", lw=1.0)
    ax.set_xlabel("Time step t (s)")
    ax.set_ylabel("SOC (state)")
    ax.set_ylim(0.3, 0.9)
    ax.legend(loc="upper right", fontsize=12, framealpha=0.9)
    ax.set_title("Cost-to-go $J^*_t$(SOC) on US06  [g]", fontsize=14)
    cb = fig.colorbar(im, ax=ax, pad=0.02, extend="max")
    cb.set_label("$\\min_{P_{fc,prev}} J^*_t$  (g H$_2$ + penalties)")
    ax = axes[1]
    for tsel, c in zip((0, 150, 300, 450, 600), ("#0b1f4d", "#1f4e9c", "#3f86c9", "#7fb8e6", "#e07b00")):
        ax.plot(sg, Jm_plot[tsel], color=c, lw=2.0, label="t = %d s" % tsel)
    ax.axvline(par.soc_ref, color="#333333", ls="--", lw=1.0, label="SOC$_{ref}$")
    ax.set_xlabel("SOC")
    ax.set_ylabel("$J^*_t$(SOC)  (g)")
    ax.set_ylim(0, 600)
    ax.set_xlim(0.3, 0.9)
    ax.legend(fontsize=11, loc="upper right")
    ax.set_title("Slices at fixed t", fontsize=14)
    fig.tight_layout()
    save(fig, "fig_cost_to_go.png")

    # ---- fig_compare_bars
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=200)
    w = 0.2
    for k, nm in enumerate(STRATS):
        vals = [R["cycles"][c]["strategies"][nm]["h2_equiv_g_per_100km"] / 1000.0 for c in CYCLES]
        xs = np.arange(len(CYCLES)) + (k - 1.5) * w
        ax.bar(xs, vals, w * 0.92, color=COL[nm], label=nm)
        for x, c, val in zip(xs, CYCLES, vals):
            extra = R["cycles"][c]["strategies"][nm]["extra_h2_vs_dp_pct"]
            lab = "%.3f" % val if nm == "DP" else "+%.1f%%" % extra
            ax.text(x, val + 0.012, lab, ha="center", va="bottom", fontsize=10.5,
                    fontweight="bold" if nm == "DP" else "normal")
    ax.set_xticks(np.arange(len(CYCLES)))
    ax.set_xticklabels(["%s\n(DP: %.1f g over %.1f km)" % (c, R["cycles"][c]["strategies"]["DP"]["h2_equiv_g"],
                                                          R["cycles"][c]["info"]["distance_km"]) for c in CYCLES])
    ax.set_ylabel("SOC-corrected equivalent H$_2$ (kg / 100 km)")
    ax.set_ylim(0, max(R["cycles"][c]["strategies"][s]["h2_equiv_g_per_100km"] for c in CYCLES for s in STRATS) / 1000 * 1.22)
    ax.legend(ncol=4, loc="upper center", fontsize=12.5)
    ax.grid(axis="x", visible=False)
    ax.set_title("Offline DP vs causal baselines: equivalent hydrogen consumption")
    fig.tight_layout()
    save(fig, "fig_compare_bars.png")

    # ---- fig_efficiency_hist
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), dpi=200, sharex=True, sharey=True)
    bins = np.arange(0, 62.01, 2.0)
    for ax, nm in zip(axes.ravel(), STRATS):
        p = tr[nm]["p_fc"]
        on = p > 1e-9
        hgt, _ = np.histogram(p[on], bins=bins)
        share = 100.0 * hgt / len(p)
        ax.bar(bins[:-1] + 1.0, np.minimum(share, 30.0), 1.8, color=COL[nm], alpha=0.85)
        for b0, sh in zip(bins[:-1], share):
            if sh > 30.0:                      # bar clipped at the axis limit: print its value
                ax.text(b0 + 3.5, 13.0, "%.0f%% of steps\nat %.0f kW" % (sh, b0 + 1.0), fontsize=12, color=COL[nm], va="top")
        ax.set_ylim(0, 30)
        ax.grid(axis="x", visible=False)
        a2 = ax.twinx()
        a2.plot(pp[1:], fc_eff(pp[1:], par), color="#333333", lw=1.6)
        a2.set_ylim(0, 0.6)
        a2.grid(False)
        a2.spines["right"].set_visible(True)
        if ax in (axes[0, 1], axes[1, 1]):
            a2.set_ylabel("Efficiency")
        else:
            a2.set_yticklabels([])
        ax.set_title("%s:  $\\eta_{fc}\\geq$0.5: %.1f%%,  off: %.1f%%" % (
            nm, S[nm]["eta_ge_50_pct"], 100 - S[nm]["fc_on_share_pct"]), fontsize=13)
        ax.set_xlim(0, 60)
    for ax in axes[1]:
        ax.set_xlabel("Fuel cell power $P_{fc}$ (kW)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share of time steps (%)")
    fig.suptitle("Where does the fuel cell operate on US06?  (bars: operating points, line: efficiency curve)", fontsize=14, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    save(fig, "fig_efficiency_hist.png")

    # ---- fig_grid_sensitivity
    g = R["grid_sensitivity_us06"]
    gs = [x for x in g if x["vary"] == "n_soc"]
    gp = [x for x in g if x["vary"] == "n_pfc"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), dpi=200)
    ax = axes[0]
    ax.plot([x["n_soc"] for x in gs], [x["h2_equiv_g"] for x in gs], "o-", color=COL["DP"], label="vary SOC points (101 power points)")
    ax.plot([x["n_pfc"] for x in gp], [x["h2_equiv_g"] for x in gp], "s--", color=COL["Rule-based"], label="vary power points (101 SOC points)")
    ax.set_xscale("log")
    ax.set_xticks([16, 26, 51, 101, 201, 401])
    ax.set_xticklabels(["16", "26", "51", "101", "201", "401"])
    ax.minorticks_off()
    ax.set_xlabel("Grid points per dimension")
    ax.set_ylabel("Equivalent H$_2$ on US06 (g)")
    y0_, y1_ = ax.get_ylim()
    ax.set_ylim(y0_, y1_ + 0.38 * (y1_ - y0_))          # head-room so the legend covers no data point
    ax.legend(fontsize=11.5, loc="upper right")
    ax.set_title("Solution quality", fontsize=14)
    ax = axes[1]
    ax.plot([x["n_soc"] for x in gs], [x["runtime_s"] for x in gs], "o-", color=COL["DP"], label="vary SOC points")
    ax.plot([x["n_pfc"] for x in gp], [x["runtime_s"] for x in gp], "s--", color=COL["Rule-based"], label="vary power points")
    ax.set_xscale("log")
    ax.set_xticks([16, 26, 51, 101, 201, 401])
    ax.set_xticklabels(["16", "26", "51", "101", "201", "401"])
    ax.minorticks_off()
    ax.set_xlabel("Grid points per dimension")
    ax.set_ylabel("Runtime, backward + forward (s)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=11.5, loc="upper left")
    ax.set_title("Computational cost", fontsize=14)
    fig.suptitle("Grid sensitivity of the DP (US06, 600 stages)", fontsize=15, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_grid_sensitivity.png")

    # ---- fig_ramp_sensitivity
    rs = R["ramp_sensitivity_us06"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), dpi=200, gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    xs = np.arange(len(rs))
    ax.bar(xs, [x["h2_equiv_g"] for x in rs], 0.62, color=[COL["DP"] if x["ramp_kw_per_s"] == 4 else "#9db7e0" for x in rs])
    for x, r_ in zip(xs, rs):
        ax.text(x, r_["h2_equiv_g"] + 0.05, "%.1f" % r_["h2_equiv_g"], ha="center", va="bottom", fontsize=12)
    ax.set_xticks(xs)
    ax.set_xticklabels(["%g\n(%.1f)" % (x["ramp_kw_per_s"], x["mspv_kw2"]) for x in rs])
    lo = min(x["h2_equiv_g"] for x in rs)
    hi = max(x["h2_equiv_g"] for x in rs)
    ax.set_ylim(lo - 1.0, hi + 0.6)
    ax.set_xlabel("Ramp limit (kW/s)   (in brackets: MSPV, kW$^2$)")
    ax.set_ylabel("Equivalent H$_2$ on US06 (g)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Tighter ramp = more H$_2$", fontsize=14)
    ax = axes[1]
    for rr, c in zip((1.0, 4.0, 60.0), ("#e07b00", COL["DP"], "#2e8b57")):
        ax.plot(tt, ramp_traj[rr]["p_fc"], color=c, lw=1.8, label="%g kW/s" % rr)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 54)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Optimal $P_{fc}$ (kW)")
    ax.legend(ncol=3, fontsize=12, loc="upper center")
    ax.set_title("Optimal $P_{fc}$, first 160 s of US06", fontsize=14)
    fig.suptitle("Effect of the ramp-rate constraint (the reason $P_{fc,t-1}$ is a state)", fontsize=15, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig_ramp_sensitivity.png")


# ============================================================================ markdown
ROW_FMT = [("final_soc", "%.3f"), ("h2_actual_g", "%.2f"), ("soc_correction_g", "%.2f"), ("h2_equiv_g", "%.2f"),
           ("rel_fuel_economy_pct", "%.2f"), ("mspv_kw2", "%.3f"), ("eta_ge_50_pct", "%.2f"),
           ("eta_ge_30_pct", "%.2f"), ("eta_ge_10_pct", "%.2f"), ("h2_equiv_g_per_100km", "%.1f")]


def write_markdown(R):
    par = R["meta"]["params"]
    cal = R["calibration"]
    L = []
    A = L.append
    A("# DP solution of the FCHEV energy-management problem on real EPA cycles\n")
    A("Generated by `code/run_all.py`; the result tables are read from `code/results.json`; a few side experiments quoted in the text (0.75 %, 1.1-11.9 %, 242.87 g) are not stored there "
      "(self-check v re-parses the result tables and compares them with the JSON).\n")
    A("## 1. What was solved\n")
    A("- Real problem: how should a fuel cell hybrid electric vehicle (60 kW fuel cell + 6 Ah / 350 V battery, 1800 kg) "
      "split the power demand between fuel cell and battery, second by second, to use the least hydrogen over a whole trip?")
    A("- Real data: the official EPA dynamometer driving schedules US06 (the paper's test Cycle I), UDDS and HWFET "
      "(HWFET is one of the paper's training cycles), 1 Hz speed traces from epa.gov (`data/*.txt`).")
    A("- Method: deterministic finite-horizon dynamic programming, exactly the formulation of Section 3.2 of the paper "
      "(state x = [SOC, P_fc,t-1], action u = P_fc,t, Bellman recursion Eq. 11, stage cost Eq. 12, terminal cost Eq. 13, "
      "101 grid points for each of SOC, previous fuel cell power and action), followed by a forward pass from SOC0 = 0.65.")
    A("- Code: `code/fchev_model.py` (model), `code/dp_solver.py` (backward recursion + forward pass), "
      "`code/baselines.py` (3 causal baselines), `code/calibrate_demand.py` (drivetrain calibration on the paper's Fig. 9a), "
      "`code/run_all.py` (everything), `code/toy_example.py` (hand example), `code/verify_dp.py` (independent re-implementation and optimality attack).\n")
    A("### DP formulation in one table\n")
    A("| Element | Definition |")
    A("|---|---|")
    A("| Stage | t = 0 ... N-1, one per second (US06: N = %d, UDDS: %d, HWFET: %d) |" % tuple(R["cycles"][c]["info"]["n_steps"] for c in CYCLES))
    A("| State | x_t = [SOC_t, P_fc,t-1]; SOC grid 101 points on [0.30, 0.90] (step 0.006); P_fc,t-1 grid 101 points on [0, 60] kW (step 0.6 kW) |")
    A("| Action | u_t = P_fc,t on the same 101-point grid |")
    A("| Dynamics | P_bat = P_dem - eta_dc * P_fc (Eq. 3); I_bat from Eq. 8; SOC_t+1 = SOC_t - I_bat*dt/(3600 Q) (Eq. 9) |")
    A("| Constraints | 0 <= P_fc <= 60 kW; abs(P_fc,t - P_fc,t-1) <= 4 kW/s; -70 <= P_bat <= 100 kW; 0.30 <= SOC <= 0.90; violation = infinite cost |")
    A("| Stage cost | L = [mdot_H2(P_fc) + 10 * max(0, 0.65 - SOC_t)] * dt (Eq. 12) |")
    A("| Terminal cost | J_N = 100 (SOC_N - 0.65)^2 + 100 max(0, 0.65 - SOC_N)^2 (Eq. 13) |")
    A("| Bellman | J_t(x) = min over feasible u of [ L(x,u) + J_t+1(x') ] (Eq. 11) |")
    A("| Off-grid states | linear interpolation of J_t+1 in SOC; P_fc needs none because action grid = state grid |")
    A("| Forward pass | SOC kept continuous; at each step the Bellman minimisation is repeated with the stored J_t+1 |\n")

    A("## 2. Assumptions\n")
    A("The paper gives Table 1 and the cost weights, but shows the component characteristics only as figures. "
      "Everything marked ASSUMED is our choice; curves marked 'digitised' were read off the raster figures embedded in the PDF, "
      "not taken from tables. CALIBRATED means: fitted by least squares to a curve the paper publishes (never to a hydrogen result).\n")
    A("| Quantity | Value used | Source |")
    A("|---|---|---|")
    rows = [
        ("Vehicle mass, rolling coefficient, C_D, frontal area", "1800 kg, 0.009, 0.371, 2.37 m^2", "GIVEN (Table 1)"),
        ("Fuel cell max power / ramp limit", "60 kW / 4 kW/s", "GIVEN (Table 1)"),
        ("Battery capacity, SOC window, initial SOC, power limits", "6 Ah, 0.30-0.90, 0.65, -70...100 kW", "GIVEN (Table 1)"),
        ("Sampling interval", "1 s", "GIVEN (Table 1)"),
        ("Cost weights lambda_soc, lambda_term, lambda_low; SOC_ref = SOC_term,min", "10, 100, 100; 0.65", "GIVEN (Sec. 3.2)"),
        ("Grid", "101 x 101 states, 101 actions", "GIVEN (Sec. 3.2)"),
        ("Battery efficiencies in Eq. 24", "0.95 charge, 0.98 discharge", "GIVEN (Sec. 4.2)"),
        ("Road grade", "0 (level road)", "GIVEN (Sec. 2.1)"),
        ("Fuel cell H2-rate curve mdot(P)", "quartic fitted to 44 points digitised from the efficiency curve of Fig. 3: "
         "mdot = %.5f + %.5f P + %.3e P^2 %+.3e P^3 %+.3e P^4 g/s (P in kW); peak efficiency 0.530 at 8.3 kW, 0.369 at 60 kW, 1.354 g/s at 60 kW"
         % tuple(R["meta"]["fc_mdot_poly_c0_to_c4"]), "ASSUMED (digitised Fig. 3)"),
        ("Hydrogen flow at exactly P_fc = 0", "0 g/s (stack shut down, no start-up cost). The fitted curve tends to 0.0123 g/s as P -> 0 "
         "(idle flow); the 'idle' variant in Section 7 uses that instead", "ASSUMED"),
        ("Hydrogen LHV", "120 MJ/kg", "ASSUMED (standard value; reproduces Fig. 3 red vs blue curve within 1-4 %)"),
        ("Battery V_oc(SOC)", "piecewise linear through 312, 321, 330, 333, 338, 343, 348, 354, 361, 368, 372 V at SOC 0, 0.1, ..., 1", "ASSUMED (digitised Fig. 4)"),
        ("Battery R_chg(SOC)", "0.340, 0.320, 0.280, 0.225, 0.200, 0.195, 0.200, 0.222, 0.220, 0.211, 0.200 ohm", "ASSUMED (digitised Fig. 4)"),
        ("Battery R_dis(SOC)", "0.750, 0.560, 0.311, 0.229, 0.210, 0.201, 0.200, 0.200, 0.210, 0.220, 0.230 ohm", "ASSUMED (digitised Fig. 4)"),
        ("Wheel-to-bus efficiency in traction, eta_m (Eq. 2, P_wh >= 0)", "%.3f (least-squares fit %.3f +- %.3f)" % (
            par["eta_m"], cal["fit_central"]["eta_m"], cal["fit_central"]["eta_m_sd"]), "CALIBRATED on the digitised P_dem trace of Fig. 9a (Section 4a)"),
        ("Recovered fraction of braking wheel power (Eq. 2, P_wh < 0)", "%.2f (least-squares fit %.3f +- %.3f). Eq. 2 as printed would use eta_m here; "
         "the paper's own trace shows far less regeneration than that" % (par["eta_regen"], cal["fit_central"]["eta_regen"], cal["fit_central"]["eta_regen_sd"]),
         "CALIBRATED on Fig. 9a (Section 4a)"),
        ("DC/DC efficiency eta_dc", "%.2f" % par["eta_dc"], "ASSUMED"),
        ("Air density, g, rotating-mass factor delta", "%.1f kg/m^3, %.2f m/s^2, %.2f" % (par["rho_air"], par["g"], par["delta"]), "ASSUMED"),
        ("Reference fuel cell efficiency eta_fc,ref in Eq. 24", "%.2f" % par["eta_fc_ref"], "ASSUMED"),
        ("eta_bat in Eq. 24", "final SOC below 0.65: correction = E/(eta_fc,ref eta_dc LHV)/0.95 (positive); "
         "final SOC above 0.65: correction = E*0.98/(eta_fc,ref eta_dc LHV) (negative)", "ASSUMED (paper does not say which efficiency is used when)"),
        ("Initial previous fuel cell power P_fc,-1", "0 kW (vehicle starts at standstill)", "ASSUMED"),
        ("Minimum fuel cell power", "0 kW", "ASSUMED"),
        ("Speed-to-power discretisation", "step t uses the sampled speed v_t and the central difference a_t = (v_t+1 - v_t-1)/(2 dt); rolling resistance only when moving",
         "CALIBRATED on Fig. 9a (rms %.2f kW, against %.2f kW for the interval difference a = (v_t+1 - v_t)/dt)" % (
             cal["fit_central"]["rms_kw"], cal["fit_interval"]["rms_kw"])),
        ("Regeneration limit", "recovered braking power is additionally limited to the 70 kW battery charge limit (never reached on these 3 cycles)", "ASSUMED"),
        ("Full battery", "charging power that would push SOC above 0.90 is dissipated (SOC saturates); never happens on the DP trajectories", "ASSUMED"),
        ("Auxiliary loads (air conditioning etc.)", "none", "ASSUMED"),
    ]
    for r in rows:
        A("| %s | %s | %s |" % r)
    A("")

    A("## 3. Results\n")
    A("Definitions: equivalent H2 = actual H2 + SOC correction (Eq. 24). Relative fuel economy = DP equivalent H2 / strategy equivalent H2 "
      "(as in the paper's Table 2). MSPV = mean squared fuel cell power variation (Eq. 25, with P_fc,-1 = 0). "
      "Efficiency shares are over ALL time steps; a step with P_fc = 0 (fuel cell off) has efficiency defined as 0 and fails every threshold. "
      "Baselines: Rule-based = filtered-demand power follower with SOC feedback and on/off hysteresis; Load-following = fuel cell tracks the demand "
      "within its ramp limit; Thermostat = on/off at 25 kW between SOC 0.65 and 0.75, plus two protection rules (full power below SOC 0.50; fuel cell assist when demand exceeds 50 kW). Without these two rules the US06 gap would be 0.75 % instead of 1.69 %. All baselines are causal and obey the same power and ramp limits.\n")
    for cyc in CYCLES:
        C = R["cycles"][cyc]
        A("### %s (%d s, %.2f km, mean demand %.2f kW, peak %.1f kW, min %.1f kW)\n" % (
            cyc, C["info"]["n_steps"], C["info"]["distance_km"], C["info"]["p_dem_mean_kw"],
            C["info"]["p_dem_max_kw"], C["info"]["p_dem_min_kw"]))
        A("| Strategy | Final SOC | Actual H2 (g) | SOC corr. (g) | Equivalent H2 (g) | Rel. fuel economy (%) | MSPV (kW^2) | eta>=0.5 (%) | eta>=0.3 (%) | eta>=0.1 (%) | g/100 km |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for s in STRATS:
            m = C["strategies"][s]
            A("| %s:%s | " % (cyc, s) + " | ".join(f % m[k] for k, f in ROW_FMT) + " |")
        A("")
        dpm = C["strategies"]["DP"]
        A("DP on %s: fuel cell on in %.1f %% of the steps (efficiency shares among on-steps only: >=0.5 %.1f %%, >=0.3 %.1f %%), "
          "mean P_fc %.2f kW, max P_fc %.1f kW, SOC range %.3f-%.3f, DP objective J = %.3f g (cost-to-go table value J_0 = %.3f g), "
          "backward recursion %.2f s + forward pass %.2f s.\n" % (
              cyc, dpm["fc_on_share_pct"], dpm["eta_ge_50_on_pct"], dpm["eta_ge_30_on_pct"], dpm["pfc_mean_kw"], dpm["pfc_max_kw"],
              dpm["soc_min"], dpm["soc_max"], dpm["dp_objective_J"], C["checks"]["J0_table_g"],
              C["dp"]["runtime_backward_s"], C["dp"]["runtime_forward_s"]))
    A("### Extra hydrogen used by each baseline relative to DP (equivalent H2)\n")
    A("| Cycle | Rule-based | Load-following | Thermostat |")
    A("|---|---|---|---|")
    for cyc in CYCLES:
        S = R["cycles"][cyc]["strategies"]
        A("| %s | +%.2f %% | +%.2f %% | +%.2f %% |" % (cyc, S["Rule-based"]["extra_h2_vs_dp_pct"],
                                                    S["Load-following"]["extra_h2_vs_dp_pct"], S["Thermostat"]["extra_h2_vs_dp_pct"]))
    A("")
    A("Reading the results:\n")
    A("- DP is the best strategy on every cycle, both in equivalent hydrogen and in its own objective J. "
      "Strictly, DP is optimal for J (hydrogen + SOC penalties, Eqs. 12-13), not for the equivalent hydrogen itself; "
      "the cost-to-go table value J_0 is %.1f-%.1f %% above the J actually achieved by the forward pass (linear SOC interpolation of the cost-to-go overestimates slightly here)." % (
          min(100 * (R["cycles"][c]["checks"]["J0_table_g"] / R["cycles"][c]["strategies"]["DP"]["dp_objective_J"] - 1) for c in CYCLES),
          max(100 * (R["cycles"][c]["checks"]["J0_table_g"] / R["cycles"][c]["strategies"]["DP"]["dp_objective_J"] - 1) for c in CYCLES)))
    A("- The DP keeps the fuel cell in a smooth band near its efficient region and lets the battery absorb the peaks and the braking energy; "
      "the load-following baseline has the roughest fuel cell power (largest MSPV) and the thermostat spends most of its on-time at 25 kW where efficiency is below 0.5.")
    A("- On US06 the mean demand (%.1f kW on the bus) goes with a mean DP fuel cell power of %.1f kW, above the %.1f kW at which the efficiency drops below 0.5; "
      "that is why the DP's eta >= 0.5 share is low on US06 and high on HWFET." % (
          R["cycles"]["US06"]["info"]["p_dem_mean_kw"], R["cycles"]["US06"]["strategies"]["DP"]["pfc_mean_kw"], R["meta"]["pfc_eta50_upper_kw"]))
    bsoc = [R["cycles"][c]["strategies"][b]["final_soc"] for c in CYCLES for b in BASELINES]
    gaps = [R["cycles"][c]["strategies"][b]["extra_h2_vs_dp_pct"] for c in CYCLES for b in BASELINES]
    A("- The gap to the baselines is %.1f-%.1f %%; on US06 it is smaller than the paper's 12.5 %% gap to its fuzzy-rule strategy (242.275 vs 215.408 g). Our baselines are hand-tuned for these cycles "
      "and end at SOC %.2f-%.2f, so their equivalent H2 contains a SOC correction (Eq. 24) whose size depends on the assumed eta_fc,ref = %.2f. "
      "Measured with the DP's own objective J (which also charges for running below SOC_ref), the baselines are much further away: see `dp_objective_J` in results.json.\n" % (
          min(gaps), max(gaps), min(bsoc), max(bsoc), par["eta_fc_ref"]))

    A("## 4. Comparison with the paper's Table 2 / Table 3 (US06, DP row)\n")
    u = R["cycles"]["US06"]["strategies"]["DP"]
    P = R["paper_us06_dp"]
    A("| Quantity | Paper (DP) | This project (DP) |")
    A("|---|---|---|")
    A("| Final SOC | %.3f | %.3f |" % (P["final_soc"], u["final_soc"]))
    A("| Actual H2 (g) | %.3f | %.3f |" % (P["h2_actual_g"], u["h2_actual_g"]))
    A("| SOC correction (g) | %.0f | %.3f |" % (P["soc_correction_g"], u["soc_correction_g"]))
    A("| Equivalent H2 (g) | %.3f | %.3f |" % (P["h2_equiv_g"], u["h2_equiv_g"]))
    A("| MSPV (kW^2) | %.3f | %.3f |" % (P["mspv_kw2"], u["mspv_kw2"]))
    A("| Share eta_fc >= 0.5 (%%) | %.2f | %.2f |" % (P["eta_ge_50_pct"], u["eta_ge_50_pct"]))
    A("| Share eta_fc >= 0.3 (%%) | %.0f | %.2f |" % (P["eta_ge_30_pct"], u["eta_ge_30_pct"]))
    A("| Share eta_fc >= 0.1 (%%) | %.0f | %.2f |" % (P["eta_ge_10_pct"], u["eta_ge_10_pct"]))
    A("| Distance (km) | 12.9 | %.2f |" % u["distance_km"])
    A("")
    ratio = u["h2_equiv_g"] / P["h2_equiv_g"]
    ms = {x["variant"]: x for x in R["model_sensitivity_us06"]}
    unc = ms["UNCALIBRATED first guess: eta_m = 0.92 both directions, interval difference"]
    dc1 = ms["DC/DC efficiency 1.00 instead of 0.95"]
    fcc = cal.get("fc_curve_check")
    A("Our DP needs %.1f g against the paper's %.1f g on US06: %+.1f %%. The paper's Table 2 is therefore reproduced to within about %.0f %%, not exactly. "
      "What we know about the difference:\n" % (u["h2_equiv_g"], P["h2_equiv_g"], 100 * (ratio - 1), np.ceil(abs(100 * (ratio - 1)))))
    A("1. **Power demand (Section 4a).** With a textbook drivetrain guess (eta_m = 0.92 in both directions) our mean US06 demand was %.2f kW and the DP needed only %.1f g "
      "(%+.1f %% against the paper). The paper's own demand trace in Fig. 9a is clearly higher in traction and much lower in braking, so the drivetrain factors were "
      "calibrated on that trace (mean demand now %.2f kW). No hydrogen number was used for this." % (
          unc["p_dem_mean_kw"], unc["h2_equiv_g"], 100 * (unc["h2_equiv_g"] / P["h2_equiv_g"] - 1), R["cycles"]["US06"]["info"]["p_dem_mean_kw"]))
    A("2. **DC/DC efficiency is not given.** We assume eta_dc = %.2f. With eta_dc = 1.00 the DP needs %.1f g (%+.1f %% against the paper). "
      "The paper's traces hint at a value near 1: its IQL fuel cell trace in Fig. 9a averages about %.1f kW, which at eta_dc = 0.95 would put only %.1f kW on the bus, "
      "less than the %.1f kW mean of our calibrated demand model for that figure, while the battery (SOC 0.650 to 0.602) can only supply a few tenths of a kW. "
      "Digitising error of a few percent prevents a firm conclusion, so eta_dc was NOT tuned." % (
          par["eta_dc"], dc1["h2_equiv_g"], 100 * (dc1["h2_equiv_g"] / P["h2_equiv_g"] - 1),
          fcc["iql_pfc_mean_kw"] if fcc else float("nan"), 0.95 * fcc["iql_pfc_mean_kw"] if fcc else float("nan"),
          cal["adopted"]["model_mean_kw"]))
    if fcc:
        A("3. **Digitised fuel cell curve.** Check that does not involve our DP: integrating our mdot(P) over the paper's IQL fuel cell power trace (digitised from Fig. 9a) "
          "gives %.1f g; the paper's Table 2 reports %.1f g for IQL (ratio %.3f). The magnitudes agree, but this compares one run with a three-run mean, so it does not measure the curve error by itself. "
          "The paper's own red (H2 rate) and blue (efficiency) curves in Fig. 3 differ by 1-4 %% when converted with LHV = 120 MJ/kg." % (
              fcc["iql_h2_with_our_curve_g"], fcc["paper_iql_actual_h2_g"], fcc["ratio"]))
    A("4. **Fuel cell at zero power.** We allow a free shut-down (0 g/s at 0 kW), so our DP switches the fuel cell off in %.1f %% of the US06 steps; "
      "that is why our shares for eta >= 0.3 and eta >= 0.1 are %.1f %% instead of the paper's 100 %%. Among the on-steps our shares are %.1f %% (>= 0.3) and %.1f %% (>= 0.5). "
      "The paper's DP never goes below about 1 kW, which suggests a minimum power or an idle consumption that the paper does not state." % (
          100 - u["fc_on_share_pct"], u["eta_ge_30_pct"], u["eta_ge_30_on_pct"], u["eta_ge_50_on_pct"]))
    A("5. **Share of points with eta >= 0.5.** Paper %.1f %%, ours %.1f %%. In our fuel cell model the efficiency is at least 0.5 between %.1f and %.1f kW. "
      "The paper's 215 g corresponds to a mean fuel cell power of roughly 20-21 kW, right at that upper edge; our mean is %.1f kW, just above it, "
      "so this share is extremely sensitive to the few percent of extra demand discussed in items 1-2." % (
          P["eta_ge_50_pct"], u["eta_ge_50_pct"], R["meta"]["pfc_eta50_lower_kw"], R["meta"]["pfc_eta50_upper_kw"], u["pfc_mean_kw"]))
    A("6. **SOC correction.** The paper reports a correction of 0 g for DP although its final SOC is 0.659; we apply a piecewise version of Eq. 24 to every strategy (divide by 0.95 below SOC_ref, multiply by 0.98 above), "
      "so our DP gets %.2f g for ending at %.3f. Back-calculating the paper's other rows gives inconsistent values of eta_fc,ref*eta_dc*eta_bat "
      "(about 0.61 for the fuzzy-rule row, about 0.37 for the IQL row), so Eq. 24 cannot be reproduced exactly; we use eta_fc,ref = %.2f. "
      "Scale check: for a final SOC of 0.602 our Eq. 24 gives %+.2f g (paper's IQL row: +8.14 g); for 0.685 it gives %+.2f g (paper's fuzzy-rule row: -3.62 g)." % (
          u["soc_correction_g"], u["final_soc"], par["eta_fc_ref"], R["meta"]["eq24_at_0602_g"], R["meta"]["eq24_at_0685_g"]))
    A("7. **Cycle length.** The EPA file has 601 samples (0-600 s); the paper quotes 596 s. The calibration finds the paper's trace shifted by %.1f s, "
      "so the paper probably treats the standstill seconds at the two ends differently. Demand is zero there, but the DP may still pre-charge the battery, so the effect on hydrogen is small, not zero: dropping the first 3 s and the last 1 s gives %.2f g instead of %.2f g." % (
          cal["adopted"]["lag_s"], _us06_trimmed_h2(), u["h2_equiv_g"]))
    A("8. **What does agree.** Final SOC (paper 0.659, ours %.3f), SOC range (ours %.2f-%.2f; paper's Fig. 9c: about 0.63-0.80), "
      "MSPV (paper 3.8, ours %.1f kW^2), and the qualitative behaviour: smooth fuel cell power, battery covering the transients, "
      "SOC held above the reference by the running penalty and returned to it at the end.\n" % (
          u["final_soc"], u["soc_min"], u["soc_max"], u["mspv_kw2"]))

    A("### 4a. How the drivetrain was calibrated (`code/calibrate_demand.py`, `figures/fig_demand_calibration.png`)\n")
    A("The paper shows its motor only as a 3-D efficiency map (Fig. 2), so Eq. 2 cannot be rebuilt from the text. Fig. 9a, however, plots the resulting P_dem(t) on US06. "
      "We read %d points of that blue dotted curve off the raster embedded in the PDF and fitted the two factors of Eq. 2 by least squares, with the wheel power from Eq. 1, "
      "the EPA speed trace, delta = %.2f and air density %.1f kg/m^3.\n" % (cal["n_points"], par["delta"], par["rho_air"]))
    A("| Model of P_dem | eta_m (traction) | Regen factor | RMS error vs Fig. 9a (kW) | Peak P_dem (kW) | Min P_dem (kW) |")
    A("|---|---|---|---|---|---|")
    fc_, fi_ = cal["fit_central"], cal["fit_interval"]
    A("| Paper, Fig. 9a (digitised; dotted line, so extremes are approximate) | - | - | - | about %.0f | about %.0f |" % (cal["paper_trace_max_kw"], cal["paper_trace_min_kw"]))
    A("| First guess: 0.92 both directions, interval difference | 0.920 | 0.920 | %.2f | %.1f | %.1f |" % (
        cal["textbook_092"]["rms_kw"], unc["p_dem_max_kw"], unc["p_dem_min_kw"]))
    A("| One efficiency for both directions (Eq. 2 as printed), central difference | %.3f | %.3f | %.2f | - | - |" % (
        cal["fit_central_single_eta"]["eta_m"], cal["fit_central_single_eta"]["eta_m"], cal["fit_central_single_eta"]["rms_kw"]))
    A("| Two factors, interval difference a = (v_t+1 - v_t)/dt | %.3f | %.3f | %.2f | %.1f | %.1f |" % (
        fi_["eta_m"], fi_["eta_regen"], fi_["rms_kw"], fi_["model_max_kw"], fi_["model_min_kw"]))
    A("| **Two factors, central difference (adopted, rounded to %.3f / %.2f)** | %.3f | %.3f | %.2f | %.1f | %.1f |" % (
        par["eta_m"], par["eta_regen"], fc_["eta_m"], fc_["eta_regen"], fc_["rms_kw"], fc_["model_max_kw"], fc_["model_min_kw"]))
    A("")
    A("Honest reading of the calibration:\n")
    A("- Only the demand trace was fitted. The hydrogen comparison in the table above is therefore a genuine test, and it still misses by %+.1f %%." % (100 * (ratio - 1)))
    A("- The remaining error of %.1f kW is about the thickness of the dotted line in the figure." % fc_["rms_kw"])
    A("- The two numbers are *effective* factors. %.3f is below the range of the motor map in Fig. 2 (0.78-0.98) and %.2f is far below it, which may point to "
      "further losses, a regenerative-braking limit or other model differences that the text does not describe; the cause cannot be identified. The factors depend on the assumed delta and air density." % (
          par["eta_m"], par["eta_regen"]))
    A("- UDDS and HWFET use the same factors although they were calibrated on US06 only.\n")

    A("## 5. Curse of dimensionality\n")
    cd = R["curse_of_dimensionality"]
    A("| Quantity | Value |")
    A("|---|---|")
    A("| States per stage (101 SOC x 101 previous power) | %d |" % cd["states_per_stage"])
    A("| Actions per state without ramp limit | %d |" % cd["actions_per_state_full"])
    A("| Stages (US06) | %d |" % cd["stages_us06"])
    A("| States x actions x stages, US06 (full table) | %d (%.2e) |" % (cd["evals_full_us06"], cd["evals_full_us06"]))
    A("| Same for UDDS / HWFET | %d / %d |" % (cd["evals_full_all_cycles"]["UDDS"], cd["evals_full_all_cycles"]["HWFET"]))
    A("| Actions per state allowed by the 4 kW/s ramp limit on the 0.6 kW grid | at most %d (window of +/- %d grid steps = +/- %.1f kW) |" % (
        cd["actions_per_state_with_ramp"], R["cycles"]["US06"]["dp"]["ramp_window"], R["cycles"]["US06"]["dp"]["effective_ramp_kw_per_s"]))
    A("| Admissible state-action pairs x stages after ramp pruning, US06 | %d (%.1f %% of the full table) |" % (cd["evals_ramp_pruned_us06"], cd["pruned_share_pct"]))
    A("| Q-table entries our code actually builds, US06 (SOC x action x stage, then a sliding minimum over the ramp window) | %d |" % cd["evals_computed_factorised_us06"])
    A("| Brute-force enumeration of all action sequences, US06 | 101^600 = 10^%.0f sequences |" % cd["log10_enumeration_sequences_us06"])
    A("| Full table if one more 101-point state were added (e.g. fuel cell temperature) | %.2e |" % cd["if_one_more_state_with_101_points_us06"])
    A("")
    A("Notes: (1) the ramp constraint is the reason P_fc,t-1 must be a state, which multiplies the state count by 101; at the same time it prunes the action set "
      "from 101 to at most 13 per state. (2) Because the SOC transition and the hydrogen cost do not depend on P_fc,t-1, the minimisation factorises: "
      "we build one 101 x 101 table Q_t[SOC, u] per stage and take a sliding minimum over the ramp window, which is why a full cycle solves in about a second in numpy. "
      "(3) On the 0.6 kW grid the largest admissible step is 6 x 0.6 = 3.6 kW/s, so the 101-point grid uses the ramp limit slightly conservatively; "
      "with 121 points (0.5 kW) the 4 kW/s limit is met exactly (Section 6).\n")

    A("## 6. Sensitivity studies (US06)\n")
    A("### Grid size\n")
    A("| Varied | SOC points | Power points | Equivalent H2 (g) | DP objective J (g) | Final SOC | Runtime (s) | Full table size | Ramp window (kW/s) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for x in R["grid_sensitivity_us06"]:
        A("| %s | %d | %d | %.2f | %.2f | %.3f | %.2f | %.2e | %.1f |" % (
            "SOC grid" if x["vary"] == "n_soc" else "power grid", x["n_soc"], x["n_pfc"], x["h2_equiv_g"], x["dp_objective_J"],
            x["final_soc"], x["runtime_s"], x["evals_full"], x["effective_ramp_kw_per_s"]))
    A("")
    A("Runtime grows linearly with the number of SOC points and faster than linearly with the number of power points, because the ramp window also holds more candidate actions: O(N ns np (2w+1)) "
      "(a naive implementation would grow with the square of the power points). The equivalent H2 changes by well under 1 % from 101 points upward, "
      "so the paper's 101-point grid is adequate.\n")
    A("### Ramp-rate limit (121 power points, 0.5 kW step, which represents every limit exactly)\n")
    A("| Ramp limit (kW/s) | Equivalent H2 (g) | Actual H2 (g) | Final SOC | MSPV (kW^2) | eta>=0.5 (%) | Max actions per state | Pruned table size |")
    A("|---|---|---|---|---|---|---|---|")
    for x in R["ramp_sensitivity_us06"]:
        A("| %g | %.2f | %.2f | %.3f | %.3f | %.2f | %d | %.2e |" % (
            x["ramp_kw_per_s"], x["h2_equiv_g"], x["h2_actual_g"], x["final_soc"], x["mspv_kw2"], x["eta_ge_50_pct"],
            x["actions_per_state_max"], x["evals_ramp_pruned"]))
    A("")
    A("A looser ramp limit can only lower the optimal cost J (larger feasible set); the equivalent H2 follows the same trend. "
      "60 kW/s means no ramp constraint at all, in which case P_fc,t-1 is no longer needed as a state.\n")

    A("## 7. Sensitivity to the assumptions the paper does not specify (US06, DP)\n")
    A("| Variant | Mean P_dem (kW) | Actual H2 (g) | Equivalent H2 (g) | Final SOC | Min SOC | MSPV (kW^2) | eta>=0.5 (%) | eta>=0.3 (%) | P_fc > 0 (%) |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for x in R["model_sensitivity_us06"]:
        A("| %s | %.2f | %.2f | %.2f | %.3f | %.3f | %.3f | %.2f | %.2f | %.1f |" % (
            x["variant"], x["p_dem_mean_kw"], x["h2_actual_g"], x["h2_equiv_g"], x["final_soc"], x["soc_min"],
            x["mspv_kw2"], x["eta_ge_50_pct"], x["eta_ge_30_pct"], x["fc_on_share_pct"]))
    A("")
    A("The row without the running SOC penalty shows what lambda_soc does: without it the DP drains the battery (the terminal penalty of Eq. 13 alone is weak: "
      "ending 0.1 below the reference costs only 2 g) and the SOC correction then has to add the missing energy back.\n")

    A("## 8. Self-checks (all executed by `run_all.py`)\n")
    bf = R["brute_force_check"]
    sc = R["self_checks"]
    A("| Check | Result |")
    A("|---|---|")
    A("| (i) Brute force on a small instance: 6 real US06 seconds (t = 49-54 s), 5 power levels 0/15/30/45/60 kW, ramp 15 kW/s, SOC weights raised (lambda_soc 2000, lambda_term = lambda_low = 2e5) so that the optimum is not simply all-off, %d sequences enumerated with the exact continuous-SOC model | "
      "brute-force optimum J = %.6f, DP forward pass J = %.6f, DP table value J_0 = %.6f (2001 SOC points), same action sequence %s kW: %s |" % (
          bf["sequences_enumerated"], bf["J_brute_force"], bf["J_dp_forward"], bf["J_dp_table"], bf["seq_dp_kw"], "PASS" if sc["i_brute_force_small_instance"] else "FAIL"))
    A("| (i') Toy example: 27 sequences enumerated | DP cost %d = brute-force cost %d: %s |" % (
        R["toy_example"]["dp_cost"], R["toy_example"]["brute_force_cost"], "PASS" if sc["i_toy_brute_force"] else "FAIL"))
    for cyc in CYCLES:
        ck = R["cycles"][cyc]["checks"]
        A("| (ii) Constraints of the DP trajectory, %s | max ramp %.2f kW/s (limit 4), SOC %.4f-%.4f (limits 0.30-0.90), P_bat %.2f...%.2f kW (limits -70...100), "
          "SOC-saturation steps %d: %s |" % (cyc, ck["max_ramp_kw_per_s"], ck["soc_min"], ck["soc_max"], ck["pbat_min_kw"], ck["pbat_max_kw"],
                                             ck["soc_saturation_steps"], "PASS" if (ck["ramp_ok"] and ck["soc_ok"] and ck["pbat_ok"] and ck["pfc_ok"]) else "FAIL"))
    for cyc in CYCLES:
        eb = R["cycles"][cyc]["checks"]["energy_balance"]
        A("| (iii) Energy balance, %s | demand %.1f kJ = fuel cell on bus %.1f kJ + battery terminals %.1f kJ (max bus residual %.1e kW); "
          "battery: chemical %.1f kJ - ohmic loss %.1f kJ - terminal %.1f kJ = %.1e kJ; chemical energy from the V_oc integral %.1f kJ: %s |" % (
              cyc, eb["e_demand_kj"], eb["e_fc_bus_kj"], eb["e_bat_terminal_kj"], eb["bus_balance_max_residual_kw"],
              eb["e_bat_chemical_kj"], eb["e_bat_ohmic_loss_kj"], eb["e_bat_terminal_kj"], eb["battery_residual_kj"],
              eb["e_chem_from_voc_integral_kj"], "PASS" if R["cycles"][cyc]["checks"]["energy_ok"] else "FAIL"))
    A("| (ii') Baselines obey ramp, SOC and battery-power limits on all cycles | %s |" % ("PASS" if sc["ii_baseline_constraints_all_cycles"] else "FAIL"))
    A("| (iv) DP equivalent H2 <= every baseline on every cycle | %s |" % ("PASS" if sc["iv_dp_equiv_h2_le_every_baseline"] else "FAIL"))
    A("| (iv') DP objective J <= every baseline on every cycle | %s |" % ("PASS" if sc["iv_dp_objective_le_every_baseline"] else "FAIL"))
    A("| (v) Result tables of this file equal `results.json` | %s |" % (
        "PASS (%d numbers compared)" % sc["v_numbers_compared"] if sc.get("v_markdown_equals_json") else "pending"))
    A("")
    A("Independent verification (`code/verify_dp.py`, run separately): a second implementation of the model and of the backward recursion "
      "(explicit loop over the P_fc,t-1 state, three different treatments of the cost-to-go next to infeasible states) reproduces the US06 cost-to-go table "
      "and the optimal sequence of `dp_solver.py`; thousands of random feasible perturbations of the DP sequence and a greedy local search, "
      "simulated exactly without interpolation, find no improvement beyond the discretisation tolerance; "
      "the calibration of Section 4a is re-derived by an independent grid search.\n")
    A("Baseline note: when a baseline cannot ramp the fuel cell down fast enough during hard braking, the charging power above 70 kW is given to the friction brakes "
      "(regeneration curtailed on US06: " + ", ".join("%s %.0f kJ" % (s, R["cycles"]["US06"]["strategies"][s]["regen_curtailed_kj"]) for s in BASELINES) + "). "
      "The DP never needs this because it plans the ramp-down in advance.\n")

    A("## 9. Limitations\n")
    A("- DP needs the whole driving cycle in advance, so it is an offline benchmark and a teacher for learning-based controllers (the role it has in the paper), not an on-board controller.")
    A("- The result is a near-optimal solution: the Bellman recursion is exact only at grid nodes, with interpolation in between and a continuous-SOC forward pass. A local search on the action sequence still lowers J by about 0.1 % (verify_dp.py), so it is not the exact global optimum.")
    A("- The absolute hydrogen figures depend on the assumed component curves and efficiencies (Sections 2, 4 and 7); the comparison between strategies uses the same model for all of them.")
    A("- No fuel cell start-up/shut-down cost or degradation term is modelled; the ramp limit and MSPV are the only durability proxies, as in the paper.")
    A("- The baselines were tuned by hand on these cycles and receive a SOC-correction credit, so the gap mixes foresight, rule design, action grid and final SOC; it is not a clean measure of the value of foresight. Dividing by eta_bat for both signs, as Eq. 24 is printed, changes the gap range from 1.2-12.3 % to 1.1-11.9 % and keeps the ranking.\n")

    A("## 10. Figures (figures/*.png, 200 dpi)\n")
    figs = [("fig_cycles.png", "speed traces of the three EPA cycles"),
            ("fig_demand_calibration.png", "digitised P_dem of the paper's Fig. 9a against our demand model before and after calibration; 10 x 5.8 in"),
            ("fig_power_demand_us06.png", "US06 speed and DC-bus power demand"),
            ("fig_fc_curves.png", "assumed fuel cell efficiency and H2-rate curves (our version of Fig. 3)"),
            ("fig_battery_curves.png", "assumed battery V_oc and resistance curves (our version of Fig. 4)"),
            ("fig_dp_us06.png", "DP power split, fuel cell power vs baselines, SOC trajectories (like Fig. 9); 10 x 8.2 in"),
            ("fig_cost_to_go.png", "cost-to-go J_t(SOC) minimised over P_fc,prev with the near-optimal SOC path, plus slices (like Fig. 5)"),
            ("fig_compare_bars.png", "equivalent H2 per 100 km of DP and baselines on the three cycles"),
            ("fig_efficiency_hist.png", "distribution of fuel cell operating points on the efficiency curve, US06; 10 x 6.4 in"),
            ("fig_grid_sensitivity.png", "equivalent H2 and runtime vs grid size"),
            ("fig_ramp_sensitivity.png", "DP result for ramp limits 1, 2, 4, 8, 60 kW/s"),
            ("fig_toy.png", "trellis of the hand-computable toy example (see notes/toy_example.md)")]
    for f, dsc in figs:
        A("- `%s`: %s" % (f, dsc))
    with open(os.path.join(NOTES, "dp_results.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def verify_markdown():
    """Self-check (v): re-read dp_results.md, parse every row of the per-cycle
    result tables and compare each number with results.json (same rounding)."""
    with open(os.path.join(HERE, "results.json")) as fh:
        R = json.load(fh)
    with open(os.path.join(NOTES, "dp_results.md"), encoding="utf-8") as fh:
        text = fh.read()
    n, ok = 0, True
    for line in text.splitlines():
        mt = re.match(r"\| (US06|UDDS|HWFET):([A-Za-z\-]+) \| (.*) \|$", line)
        if not mt:
            continue
        cyc, s = mt.group(1), mt.group(2)
        vals = [float(x) for x in mt.group(3).split(" | ")]
        m = R["cycles"][cyc]["strategies"][s]
        for (k, f), val in zip(ROW_FMT, vals):
            n += 1
            if abs(float(f % m[k]) - val) > 1e-12:
                ok = False
                print("MISMATCH", cyc, s, k, val, m[k])
    # paper-comparison table (our column)
    u = R["cycles"]["US06"]["strategies"]["DP"]
    for label, key, f in (("Actual H2 (g)", "h2_actual_g", "%.3f"), ("Equivalent H2 (g)", "h2_equiv_g", "%.3f"),
                          ("MSPV (kW^2)", "mspv_kw2", "%.3f"), ("Final SOC", "final_soc", "%.3f")):
        mt = re.search(r"\| %s \| [-\d.]+ \| ([-\d.]+) \|" % re.escape(label), text)
        n += 1
        if not mt or abs(float(mt.group(1)) - float(f % u[key])) > 1e-12:
            ok = False
            print("MISMATCH paper table", label)
    return (ok and n == len(CYCLES) * len(STRATS) * len(ROW_FMT) + 4), n


if __name__ == "__main__":
    main()

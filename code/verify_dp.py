"""
verify_dp.py
============
Independent verification of the FCHEV dynamic-programming study.

This file deliberately does NOT call dp_solver.py's recursion or
fchev_model.py's physics functions.  It re-implements, from the paper's
equations, (1) the vehicle/battery/fuel-cell model, (2) the backward recursion
with an explicit loop over the previous-fuel-cell-power state, and (3) an exact
forward simulator.  Only the digitised curve data and the parameter set are
shared.  It then

  A. checks the model equations on hand-computable cases (units, signs);
  B. re-solves US06 on the same 101 x 101 x 101 grid with three different
     treatments of the cost-to-go next to infeasible states and compares with
     dp_solver.py;
  C. attacks the DP control sequence with random feasible perturbations and a
     greedy local search (exact, non-interpolated simulation) to see whether a
     cheaper feasible sequence exists on the same action grid;
  D. brute-forces the toy example;
  E. recomputes the reported metrics (Eq. 24, Eq. 25) from the raw trajectories.

Usage:  python3 verify_dp.py          (about one minute)
Exit code 0 = every check passed.
"""
import itertools
import math
import sys
import time

import numpy as np

import fchev_model as fm            # used for DATA (knots, Params, cycle files) ...
import dp_solver as ds              # ... and as the implementation under test
import baselines as bl

PAR = fm.Params()
CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok)))
    print("  [%s] %s %s" % ("PASS" if ok else "FAIL", name, detail))


# ----------------------------------------------------------------------------
# Independent model (written from the paper's equations)
# ----------------------------------------------------------------------------
def my_demand(v_mph, par):
    """Eqs. 1-2.  Speeds in mph, 1 mph = 1609.344 m / 3600 s.
    Central mode: step t uses v_t and a_t = (v_t+1 - v_t-1)/(2 dt) (one-sided at
    t = 0); interval mode: a_t = (v_t+1 - v_t)/dt and the mean speed."""
    v = np.asarray(v_mph, float) * 1609.344 / 3600.0
    k_regen = par.eta_m if par.eta_regen is None else par.eta_regen
    out = np.empty(len(v) - 1)
    for t in range(len(v) - 1):
        if par.accel_mode == "central":
            a = (v[t + 1] - v[t - 1]) / (2 * par.dt) if t > 0 else (v[1] - v[0]) / par.dt
            vm = v[t]
        else:
            a = (v[t + 1] - v[t]) / par.dt
            vm = 0.5 * (v[t] + v[t + 1])
        f = 0.5 * par.rho_air * par.area * par.cd * vm * vm + par.delta * par.m * a
        if vm > 0:
            f += par.f_roll * par.m * par.g
        p_wh = f * vm / 1000.0
        p = p_wh / par.eta_m if p_wh >= 0 else p_wh * k_regen
        out[t] = max(p, par.pbat_min) if par.clip_regen else p
    return out, v


def my_mdot(p, par):
    p = np.asarray(p, float)
    m = np.zeros_like(p)
    for c in fm._FC_POLY:                 # Horner
        m = m * p + c
    m = m * 120.0 / par.lhv
    if par.fc_zero_mode == "off":
        m = np.where(p <= 1e-9, 0.0, m)
    return m


def my_soc_next(soc, p_bat_kw, par):
    """Eqs. 8-9 (P in W inside the square root, capacity in A*s)."""
    soc = np.asarray(soc, float)
    p_bat_kw = np.asarray(p_bat_kw, float)
    voc = np.interp(soc, fm.BAT_SOC_KNOTS, fm.BAT_VOC_KNOTS)
    r = np.where(p_bat_kw >= 0,
                 np.interp(soc, fm.BAT_SOC_KNOTS, fm.BAT_RDIS_KNOTS),
                 np.interp(soc, fm.BAT_SOC_KNOTS, fm.BAT_RCHG_KNOTS))
    disc = voc * voc - 4.0 * r * p_bat_kw * 1000.0
    ok = disc >= 0
    cur = (voc - np.sqrt(np.maximum(disc, 0.0))) / (2.0 * r)
    return soc - cur * par.dt / (3600.0 * par.q_bat), ok, cur


def _lin(x, ys):
    """Scalar linear interpolation on the uniform SOC knots 0, 0.1, ..., 1."""
    z = min(max(x, 0.0), 1.0) * 10.0
    i = min(int(z), 9)
    return ys[i] + (ys[i + 1] - ys[i]) * (z - i)


_VOC, _RD, _RC = (list(map(float, a)) for a in (fm.BAT_VOC_KNOTS, fm.BAT_RDIS_KNOTS, fm.BAT_RCHG_KNOTS))


def my_exact_cost(p_fc, p_dem, par, ramp_limit=None, soc0=None, p_prev0=None):
    """Exact (continuous-SOC) simulation of a control sequence, pure-Python
    scalar arithmetic (third implementation of Eqs. 3, 8, 9, 12, 13).
    Returns (J, feasible, soc trajectory, p_bat)."""
    n = len(p_dem)
    ramp_limit = par.ramp * par.dt if ramp_limit is None else ramp_limit
    s = par.soc0 if soc0 is None else soc0
    prev = par.pfc_prev0 if p_prev0 is None else p_prev0
    soc = [s]
    pb = []
    cost = 0.0
    feas = True
    md = my_mdot(p_fc, par).tolist()
    u_list = np.asarray(p_fc, float).tolist()
    d_list = np.asarray(p_dem, float).tolist()
    cap = 3600.0 * par.q_bat
    for t in range(n):
        u = u_list[t]
        if abs(u - prev) > ramp_limit + 1e-9 or u < par.pfc_min - 1e-9 or u > par.pfc_max + 1e-9:
            feas = False
        b = d_list[t] - par.eta_dc * u
        if b < par.pbat_min - 1e-9 or b > par.pbat_max + 1e-9:
            feas = False
        voc = _lin(s, _VOC)
        r = _lin(s, _RD) if b >= 0 else _lin(s, _RC)
        disc = voc * voc - 4.0 * r * b * 1000.0
        if disc < 0:
            feas = False
            disc = 0.0
        cur = (voc - math.sqrt(disc)) / (2.0 * r)
        s2 = s - cur * par.dt / cap
        if b < 0:
            s2 = min(s2, par.soc_max)
        if s2 < par.soc_min - 1e-9 or s2 > par.soc_max + 1e-9:
            feas = False
        cost += (md[t] + par.lam_soc * max(0.0, par.soc_ref - s)) * par.dt
        s, prev = s2, u
        soc.append(s)
        pb.append(b)
    cost += par.lam_term * (s - par.soc_ref) ** 2 + par.lam_low * max(0.0, par.soc_term_min - s) ** 2
    return cost, feas, np.array(soc), np.array(pb)


def my_backward(p_dem, par, n_soc=101, n_pfc=101, mode="penalty"):
    """Backward recursion with an EXPLICIT previous-power state loop.

    mode = "penalty" : an infeasible neighbour enters the interpolation as 1e6
           "strict"  : any infeasible neighbour makes the interpolated value inf
           "nearest" : an infeasible neighbour is replaced by the feasible one
    Returns J (N+1, ns, np) and the grids."""
    sg = np.linspace(par.soc_min, par.soc_max, n_soc)
    ug = np.linspace(0.0, par.pfc_max, n_pfc)
    du = ug[1] - ug[0]
    w = int(math.floor(par.ramp * par.dt / du + 1e-9))
    n = len(p_dem)
    J = np.full((n + 1, n_soc, n_pfc), np.inf)
    J[n] = (par.lam_term * (sg - par.soc_ref) ** 2
            + par.lam_low * np.maximum(0.0, par.soc_term_min - sg) ** 2)[:, None]
    md = my_mdot(ug, par)
    soc_pen = par.lam_soc * np.maximum(0.0, par.soc_ref - sg)
    ds_ = sg[1] - sg[0]
    for t in range(n - 1, -1, -1):
        q = np.full((n_soc, n_pfc), np.inf)
        for k in range(n_pfc):                     # action u_k (also next P_prev)
            b = p_dem[t] - par.eta_dc * ug[k]
            if b < par.pbat_min - 1e-9 or b > par.pbat_max + 1e-9:
                continue
            s2, ok, _ = my_soc_next(sg, b, par)
            if b < 0:
                s2 = np.minimum(s2, par.soc_max)
            feas = ok & (s2 >= par.soc_min - 1e-9) & (s2 <= par.soc_max + 1e-9)
            col = J[t + 1][:, k]
            pos = np.clip((s2 - sg[0]) / ds_, 0.0, n_soc - 1.0)
            lo = np.minimum(np.floor(pos).astype(int), n_soc - 2)
            fr = pos - lo
            a_, b_ = col[lo], col[lo + 1]
            if mode == "penalty":
                val = (1 - fr) * np.minimum(a_, 1e6) + fr * np.minimum(b_, 1e6)
            elif mode == "strict":
                with np.errstate(invalid="ignore"):
                    val = np.where(fr <= 1e-12, a_, np.where(fr >= 1 - 1e-12, b_, (1 - fr) * a_ + fr * b_))
                val = np.where(np.isnan(val), np.inf, val)
            else:  # nearest feasible
                a2 = np.where(np.isfinite(a_), a_, b_)
                b2 = np.where(np.isfinite(b_), b_, a_)
                with np.errstate(invalid="ignore"):
                    val = (1 - fr) * a2 + fr * b2
                val = np.where(np.isnan(val), np.inf, val)   # both neighbours infeasible
            q[:, k] = np.where(feas, (md[k] + soc_pen) * par.dt + val, np.inf)
        for j in range(n_pfc):                     # previous fuel-cell power p_j
            k0, k1 = max(0, j - w), min(n_pfc - 1, j + w)
            best = q[:, k0].copy()
            for k in range(k0 + 1, k1 + 1):
                np.minimum(best, q[:, k], out=best)
            J[t][:, j] = best
        if mode == "penalty":
            J[t][J[t] >= 1e6] = np.inf
    return J, sg, ug, w


def my_forward(J, sg, ug, w, p_dem, par, mode="penalty"):
    n = len(p_dem)
    s = par.soc0
    kp = int(np.argmin(np.abs(ug - par.pfc_prev0)))
    md = my_mdot(ug, par)
    seq = np.empty(n)
    ds_ = sg[1] - sg[0]
    for t in range(n):
        best, bk, bs = np.inf, -1, None
        for k in range(max(0, kp - w), min(len(ug) - 1, kp + w) + 1):
            b = p_dem[t] - par.eta_dc * ug[k]
            if b < par.pbat_min - 1e-9 or b > par.pbat_max + 1e-9:
                continue
            s2, ok, _ = my_soc_next(s, b, par)
            s2 = float(s2)
            if b < 0:
                s2 = min(s2, par.soc_max)
            if (not ok) or s2 < par.soc_min - 1e-9 or s2 > par.soc_max + 1e-9:
                continue
            pos = min(max((s2 - sg[0]) / ds_, 0.0), len(sg) - 1.0)
            lo = min(int(pos), len(sg) - 2)
            fr = pos - lo
            a_, b_ = J[t + 1][lo, k], J[t + 1][lo + 1, k]
            if mode == "penalty":
                val = (1 - fr) * min(a_, 1e6) + fr * min(b_, 1e6)
            elif mode == "strict":
                val = a_ if fr <= 1e-12 else (b_ if fr >= 1 - 1e-12 else (1 - fr) * a_ + fr * b_)
            else:
                a2 = a_ if np.isfinite(a_) else b_
                b2 = b_ if np.isfinite(b_) else a_
                with np.errstate(invalid="ignore"):
                    val = (1 - fr) * a2 + fr * b2
                val = np.where(np.isnan(val), np.inf, val)   # both neighbours infeasible
            c = (md[k] + par.lam_soc * max(0.0, par.soc_ref - s)) * par.dt + val
            if c < best:
                best, bk, bs = c, k, s2
        if bk < 0 or not np.isfinite(best):
            return None
        seq[t] = ug[bk]
        s, kp = bs, bk
    return seq


def my_soc_correction(soc_f, par):
    """Eq. 24 by Simpson integration of the piecewise-linear Voc."""
    n = 4000
    x = np.linspace(soc_f, par.soc_ref, n + 1)
    y = np.interp(x, fm.BAT_SOC_KNOTS, fm.BAT_VOC_KNOTS)
    integ = (x[1] - x[0]) / 3.0 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())
    e_j = 3600.0 * par.q_bat * integ                       # A*s * V = J
    g = e_j / (par.eta_fc_ref * par.eta_dc * par.lhv * 1000.0)
    return g / par.eta_bat_chg if soc_f < par.soc_ref else g * par.eta_bat_dis


def read_mph(name):
    import os
    path = os.path.join(fm.DATA_DIR, fm.CYCLE_FILES[name])
    rows = [ln.split() for ln in open(path).read().splitlines()[2:]]
    rows = [r for r in rows if len(r) >= 2]
    return np.array([float(r[0]) for r in rows]), np.array([float(r[1]) for r in rows])


# ----------------------------------------------------------------------------
def part_a():
    print("A. Model equations")
    par = PAR
    # mph -> m/s
    check("mph to m/s factor", abs(fm.MPH_TO_MS - 1609.344 / 3600) < 1e-12)
    # Eq. 1-2 on a hand case (central difference): 19 -> 20 -> 21 m/s, step at v = 20 m/s, a = 1 m/s^2
    d = fm.power_demand(np.array([19.0, 20.0, 21.0]), par)
    f = 0.009 * 1800 * 9.81 + 0.5 * 1.2 * 2.37 * 0.371 * 20.0 ** 2 + 1.05 * 1800 * 1.0
    check("Eq.1 traction power hand case", abs(d["p_wh"][1] - f * 20.0 / 1000) < 1e-9, "%.3f kW" % d["p_wh"][1])
    check("Eq.2 traction branch divides by eta_m", abs(d["p_dem_raw"][1] - f * 20.0 / 1000 / par.eta_m) < 1e-9,
          "%.3f kW" % d["p_dem_raw"][1])
    d2 = fm.power_demand(np.array([21.0, 20.0, 19.0]), par)
    f2 = 0.009 * 1800 * 9.81 + 0.5 * 1.2 * 2.37 * 0.371 * 20.0 ** 2 - 1.05 * 1800 * 1.0
    check("Eq.2 braking branch multiplies by the regeneration factor",
          abs(d2["p_dem_raw"][1] - f2 * 20.0 / 1000 * par.eta_regen) < 1e-9, "%.3f kW" % d2["p_dem_raw"][1])
    from dataclasses import replace
    p_txt = replace(par, eta_regen=None, accel_mode="interval")
    d3 = fm.power_demand(np.array([21.0, 20.0]), p_txt)
    f3 = 0.009 * 1800 * 9.81 + 0.5 * 1.2 * 2.37 * 0.371 * 20.5 ** 2 - 1.05 * 1800 * 1.0
    check("Eq.2 exactly as printed (eta_regen=None, interval mode): P_wh*eta_m",
          abs(d3["p_dem_raw"][0] - f3 * 20.5 / 1000 * par.eta_m) < 1e-9)
    # calibration: the adopted factors must be the least-squares fit to the paper's Fig. 9a trace
    import calibrate_demand as cdm
    tc, pc = cdm.load_points()
    fit_c, fit_i = cdm.fit(tc, pc, "central"), cdm.fit(tc, pc, "interval")
    check("calibration: adopted eta_m / eta_regen equal the least-squares fit (rounded)",
          abs(fit_c["eta_m"] - par.eta_m) < 0.005 and abs(fit_c["eta_regen"] - par.eta_regen) < 0.01,
          "fit %.3f / %.3f, rms %.2f kW" % (fit_c["eta_m"], fit_c["eta_regen"], fit_c["rms_kw"]))
    check("calibration: central difference fits Fig. 9a clearly better than interval difference",
          fit_c["rms_kw"] < 0.6 * fit_i["rms_kw"], "%.2f vs %.2f kW" % (fit_c["rms_kw"], fit_i["rms_kw"]))
    # independent re-fit by brute-force grid search (no scipy)
    _, mph = read_mph("US06")
    best = (1e9, None)
    for eta in np.arange(0.60, 0.9001, 0.005):
        for k in np.arange(0.20, 0.9001, 0.01):
            pd_, _ = my_demand(mph, replace(par, eta_m=float(eta), eta_regen=float(k)))
            e = np.interp(tc + fit_c["lag_s"], np.arange(len(pd_), dtype=float), pd_) - pc
            r_ = float(np.sqrt(np.mean(e * e)))
            if r_ < best[0]:
                best = (r_, (float(eta), float(k)))
    check("calibration: independent grid search finds the same optimum",
          abs(best[1][0] - par.eta_m) <= 0.0051 and abs(best[1][1] - par.eta_regen) <= 0.0101,
          "eta_m %.3f, eta_regen %.2f, rms %.2f kW" % (best[1][0], best[1][1], best[0]))
    # whole-cycle demand: my loop vs their vectorised version
    for cyc in ("US06", "UDDS", "HWFET"):
        t, mph = read_mph(cyc)
        mine, _ = my_demand(mph, par)
        _, vv = fm.load_cycle(cyc)
        theirs = fm.power_demand(vv, par)["p_dem"]
        check("demand %s identical (independent code)" % cyc, np.abs(mine - theirs).max() < 1e-9,
              "N=%d mean %.3f kW max %.1f min %.1f" % (len(mine), mine.mean(), mine.max(), mine.min()))
    # Eq. 8: discharge 10 kW at SOC 0.65 -> I solves Voc*I - R*I^2 = P
    s2, ok, cur = my_soc_next(0.65, 10.0, par)
    voc = np.interp(0.65, fm.BAT_SOC_KNOTS, fm.BAT_VOC_KNOTS)
    r = np.interp(0.65, fm.BAT_SOC_KNOTS, fm.BAT_RDIS_KNOTS)
    check("Eq.8 root satisfies Voc*I - R*I^2 = P (W)", abs(voc * cur - r * cur ** 2 - 10000.0) < 1e-6,
          "I=%.3f A" % cur)
    check("Eq.8 smaller root chosen (I < Voc/2R)", cur < voc / (2 * r) and cur > 0)
    check("Eq.9 discharge lowers SOC by I*dt/(3600*Q)", abs((0.65 - s2) - cur / 21600.0) < 1e-15,
          "dSOC=%.6f per s" % (0.65 - s2))
    s3, _, cur3 = my_soc_next(0.65, -10.0, par)
    check("charging: I<0 and SOC rises", cur3 < 0 and s3 > 0.65, "I=%.3f A" % cur3)
    i_t, _ = fm.bat_current(0.65, 10.0)
    i_c, _ = fm.bat_current(0.65, -10.0)
    check("fchev_model.bat_current equals independent code", abs(i_t - cur) < 1e-12 and abs(i_c - cur3) < 1e-12)
    # stage cost uses SOC_t, terminal Eq. 13
    check("Eq.12 stage cost at SOC_t=0.60, 20 kW",
          abs(float(fm.stage_cost(0.60, 20.0, par)) - (float(my_mdot(20.0, par)) + 10 * 0.05)) < 1e-12)
    check("Eq.13 terminal at 0.60 = 100*0.05^2*2", abs(float(fm.terminal_cost(0.60, par)) - 0.5) < 1e-12)
    check("Eq.13 terminal at 0.70 = 100*0.05^2", abs(float(fm.terminal_cost(0.70, par)) - 0.25) < 1e-12)
    # fuel-cell curve against the digitised figure
    e = fm.FC_EFF_KNOTS_P / (my_mdot(fm.FC_EFF_KNOTS_P, par) * par.lhv)
    check("FC fit within 0.01 of digitised efficiency", np.abs(e - fm.FC_EFF_KNOTS_ETA).max() < 0.01,
          "max dev %.4f" % np.abs(e - fm.FC_EFF_KNOTS_ETA).max())
    pp = np.linspace(0.05, 60, 2400)
    md = my_mdot(pp, par)
    check("FC mdot increasing and convex on (0,60]", np.all(np.diff(md) > 0) and np.all(np.diff(md, 2) > -1e-12))
    # Eq. 24
    c = my_soc_correction(0.602, par)
    check("Eq.24 sign: deficit -> positive, surplus -> negative",
          c > 0 and my_soc_correction(0.685, par) < 0)
    check("Eq.24 equals fchev_model.soc_correction", abs(c - fm.soc_correction(0.602, par)) < 1e-6 and
          abs(my_soc_correction(0.685, par) - fm.soc_correction(0.685, par)) < 1e-6)
    print("     Eq.24 scale: SOC_f 0.602 -> %+.2f g (paper IQL row: +8.14 g); 0.685 -> %+.2f g (paper FR row: -3.62 g)"
          % (c, my_soc_correction(0.685, par)))
    check("Eq.24 magnitude within a factor 1.5 of the paper's two rows",
          1 / 1.5 < c / 8.143 < 1.5 and 1 / 1.5 < my_soc_correction(0.685, par) / -3.616 < 1.5)
    g = ds.make_grids(par)
    check("grids: 101 SOC x 101 power, SOC 0.30-0.90, P 0-60", len(g[0]) == 101 and len(g[1]) == 101 and
          abs(g[0][0] - 0.3) < 1e-12 and abs(g[0][-1] - 0.9) < 1e-12 and g[1][0] == 0 and g[1][-1] == 60)


def part_b():
    print("B. Independent backward recursion on US06 (101 x 101 x 101)")
    par = PAR
    _, mph = read_mph("US06")
    pd, v = my_demand(mph, par)
    t0 = time.perf_counter()
    sol = ds.solve_dp(pd, par)
    fw = ds.forward_simulate(sol, pd, par)
    j_their_fw, feas, soc_t, pb_t = my_exact_cost(fw["p_fc"], pd, par)
    j_their_tab = float(np.interp(par.soc0, sol["soc_grid"], sol["J"][0][:, 0]))
    print("     dp_solver: J0(table)=%.4f  J(exact forward)=%.4f  feasible=%s  (%.1f s)" % (
        j_their_tab, j_their_fw, feas, time.perf_counter() - t0))
    check("dp_solver trajectory feasible under independent exact simulation", feas)
    check("dp_solver forward SOC equals independent simulation", np.abs(soc_t - fw["soc"]).max() < 1e-12)
    out = {"pd": pd, "v": v, "seq": fw["p_fc"], "J": j_their_fw,
           "interp_gap": (j_their_tab - j_their_fw) / j_their_fw}     # table J0 minus achieved J, relative
    res = {}
    for mode in ("penalty", "strict", "nearest"):
        t0 = time.perf_counter()
        J, sg, ug, w = my_backward(pd, par, mode=mode)
        j0 = float(np.interp(par.soc0, sg, J[0][:, 0])) if np.all(np.isfinite(J[0][[58, 59], 0])) else float("inf")
        seq = my_forward(J, sg, ug, w, pd, par, mode=mode)
        if seq is None:
            print("     mine[%s]: start state infeasible / forward failed (J0=%s)" % (mode, j0))
            res[mode] = (j0, None, J)
            continue
        jf, fz, _, _ = my_exact_cost(seq, pd, par, ramp_limit=w * (ug[1] - ug[0]))
        res[mode] = (j0, jf, J)
        print("     mine[%s]: J0(table)=%.4f  J(exact forward)=%.4f  feasible=%s  share of inf states at t=0: %.1f%%  (%.1f s)"
              % (mode, j0, jf, fz, 100 * np.mean(~np.isfinite(J[0])), time.perf_counter() - t0))
        if mode == "penalty":
            dj = np.abs(np.where(np.isfinite(J), J, 0) - np.where(np.isfinite(sol["J"]), sol["J"], 0)).max()
            same_inf = np.array_equal(np.isfinite(J), np.isfinite(sol["J"]))
            check("cost-to-go table identical to dp_solver (same interpolation rule, different code path)",
                  dj < 1e-8 and same_inf, "max |dJ| = %.2e, same inf pattern = %s" % (dj, same_inf))
            check("forward sequences identical", np.array_equal(seq, fw["p_fc"]))
            out["J_tab"] = J
    jp = res["penalty"][1]
    for mode in ("strict", "nearest"):
        if res[mode][1] is not None:
            check("interpolation rule '%s' changes the achieved cost by < 0.5 %%" % mode,
                  abs(res[mode][1] - jp) / jp < 5e-3, "%.4f vs %.4f" % (res[mode][1], jp))
    check("table J0 vs exact forward J within 2 % (interpolation tolerance)",
          abs(j_their_tab - j_their_fw) / j_their_fw < 0.02,
          "%.3f vs %.3f (%.2f %%)" % (j_their_tab, j_their_fw, 100 * (j_their_tab / j_their_fw - 1)))
    # no leaked infinities / huge penalties on the optimal path
    Jt = sol["J"]
    sg = sol["soc_grid"]
    kk = np.rint(np.r_[par.pfc_prev0, fw["p_fc"]] / (sol["pfc_grid"][1])).astype(int)
    along = []
    for t in range(len(pd) + 1):
        pos = (fw["soc"][t] - sg[0]) / (sg[1] - sg[0])
        lo = min(int(pos), len(sg) - 2)
        along.append(max(Jt[t][lo, kk[t]], Jt[t][lo + 1, kk[t]]))
    along = np.array(along)
    check("no infinite/penalised cost-to-go node touched along the optimal path",
          np.all(np.isfinite(along)) and along.max() < 1e3, "max neighbour J = %.2f" % along.max())
    # finer grid for reference
    sol2 = ds.solve_dp(pd, par, n_soc=401, n_pfc=101)
    fw2 = ds.forward_simulate(sol2, pd, par)
    j2, _, _, _ = my_exact_cost(fw2["p_fc"], pd, par)
    print("     401-point SOC grid: J(exact forward)=%.4f (101-point: %.4f, diff %.3f %%)" % (
        j2, j_their_fw, 100 * (j_their_fw / j2 - 1)))
    check("101-point SOC grid within 0.5 % of 401-point grid", abs(j_their_fw / j2 - 1) < 5e-3)
    out["J_fine"] = j2
    return out


def part_c(ctx, n_random=20000, n_search=40000, seed=12345):
    print("C. Optimality attack on the DP sequence (exact simulation, same 0.6 kW action grid, same 3.6 kW/s window)")
    par = PAR
    pd, base = ctx["pd"], ctx["seq"].copy()
    du = 0.6
    ramp = 6 * du
    n = len(pd)
    rng = np.random.default_rng(seed)
    j_base, feas, _, _ = my_exact_cost(base, pd, par, ramp_limit=ramp)
    assert feas

    def propose(seq):
        s = seq.copy()
        kind = rng.integers(0, 4)
        if kind == 0:                                   # single step
            i = rng.integers(0, n)
            s[i] += du * rng.choice([-3, -2, -1, 1, 2, 3])
        elif kind == 1:                                 # block shift
            i = rng.integers(0, n)
            L = int(rng.integers(2, 80))
            s[i:i + L] += du * rng.choice([-4, -3, -2, -1, 1, 2, 3, 4])
        elif kind == 2:                                 # move energy between two blocks
            i, j = rng.integers(0, n, 2)
            L = int(rng.integers(1, 40))
            k = du * rng.choice([1, 2, 3])
            s[i:i + L] += k
            s[j:j + L] -= k
        else:                                           # smooth bump
            i = rng.integers(0, n)
            L = int(rng.integers(4, 60))
            amp = rng.choice([-1, 1]) * rng.integers(1, 6)
            seg = s[i:i + L]
            bump = np.rint(amp * np.sin(np.linspace(0, np.pi, len(seg)))) * du
            s[i:i + L] = seg + bump
        s = np.rint(np.clip(s, 0, par.pfc_max) / du) * du
        return s

    # C1: independent random perturbations of the DP sequence
    n_feas, best_gain, worse = 0, 0.0, 0
    for _ in range(n_random):
        s = propose(base)
        if np.array_equal(s, base):
            continue
        j, f, _, _ = my_exact_cost(s, pd, par, ramp_limit=ramp)
        if not f:
            continue
        n_feas += 1
        if j < j_base:
            best_gain = max(best_gain, j_base - j)
        else:
            worse += 1
    print("     C1 random: %d proposals, %d feasible, %d not better, largest single improvement %.5f g (%.4f %% of J=%.3f)"
          % (n_random, n_feas, worse, best_gain, 100 * best_gain / j_base, j_base))
    tol = ctx["interp_gap"]
    check("C1: no single random feasible perturbation improves J by more than the interpolation gap (%.2f %%)" % (100 * tol),
          best_gain / j_base < tol)

    # C2: greedy local search (accept every improvement) - cumulative gain
    cur, j_cur, acc = base.copy(), j_base, 0
    for _ in range(n_search):
        s = propose(cur)
        j, f, _, _ = my_exact_cost(s, pd, par, ramp_limit=ramp)
        if f and j < j_cur - 1e-12:
            cur, j_cur, acc = s, j, acc + 1
    gain = j_base - j_cur
    print("     C2 local search: %d proposals, %d accepted, cumulative improvement %.4f g (%.3f %% of J)"
          % (n_search, acc, gain, 100 * gain / j_base))
    print("     reference: 401-point SOC grid DP achieves J=%.4f, i.e. %.3f %% below the 101-point result"
          % (ctx["J_fine"], 100 * (j_base / ctx["J_fine"] - 1)))
    check("C2: greedy local search cannot improve the DP sequence by more than 1 % (discretisation tolerance)",
          gain / j_base < 0.01)
    return {"J_base": j_base, "c1_gain": best_gain, "c2_gain": gain, "n_feas": n_feas}


def part_d():
    print("D. Toy example by brute force")
    import toy_example as te
    best = None
    feas = 0
    for seq in itertools.product(range(3), repeat=3):
        s, c, ok = 1, 0, True
        for t, u in enumerate(seq):
            s2 = s + u - te.DEMAND[t]
            if not 0 <= s2 <= 2:
                ok = False
                break
            c += te.H2[u] + (1 if s == 0 else 0)
            s = s2
        if ok:
            feas += 1
            c += te.TERMINAL[s]
            if best is None or c < best[0]:
                best = (c, seq)
    J, pol, _ = te.backward_induction()
    check("toy optimum 9 with (Eco, Boost, Eco); 7 feasible sequences", best == (9, (1, 2, 1)) and feas == 7,
          str(best))
    exp = {0: {0: 13, 1: 9, 2: 7}, 1: {0: float("inf"), 1: 11, 2: 7}, 2: {0: 6, 1: 2, 2: 0}}
    check("toy J table equals hand calculation", all(J[t] == exp[t] for t in exp))


def part_e():
    print("E. Metrics and baselines recomputed from raw trajectories")
    par = PAR
    rows = []
    for cyc in ("US06", "UDDS", "HWFET"):
        _, mph = read_mph(cyc)
        pd, v = my_demand(mph, par)
        sol = ds.solve_dp(pd, par)
        fw = ds.forward_simulate(sol, pd, par)
        trajs = {"DP": fw}
        for nm, fn in bl.BASELINES.items():
            trajs[nm] = fn(pd, par)
        eq = {}
        for nm, tr in trajs.items():
            u = tr["p_fc"]
            h2 = float(my_mdot(u, par).sum() * par.dt)
            corr = my_soc_correction(float(tr["soc"][-1]), par)
            dpf = np.diff(np.r_[par.pfc_prev0, u])
            mspv = float(np.sum(dpf ** 2) / len(u))
            m = fm.metrics(u, pd, v, par, tr["soc"], tr["p_bat"])
            ok = (abs(m["h2_actual_g"] - h2) < 1e-9 and abs(m["soc_correction_g"] - corr) < 1e-5
                  and abs(m["mspv_kw2"] - mspv) < 1e-12)
            # constraints (same limits for everybody)
            lim = (np.abs(dpf).max() <= par.ramp + 1e-9 and u.min() >= -1e-9 and u.max() <= par.pfc_max + 1e-9
                   and tr["p_bat"].min() >= par.pbat_min - 1e-9 and tr["p_bat"].max() <= par.pbat_max + 1e-9
                   and tr["soc"].min() >= par.soc_min - 1e-9 and tr["soc"].max() <= par.soc_max + 1e-9)
            # SOC trajectory must follow Eq. 9 from the stated battery power
            s = par.soc0
            dev = 0.0
            for t in range(len(u)):
                s2, _, _ = my_soc_next(s, tr["p_bat"][t], par)
                s2 = float(s2)
                if tr["p_bat"][t] < 0:
                    s2 = min(s2, par.soc_max)
                dev = max(dev, abs(s2 - tr["soc"][t + 1]))
                s = tr["soc"][t + 1]
            # bus balance: battery power may only differ from P_dem - eta_dc*P_fc by friction braking (>= 0)
            brake = tr["p_bat"] - (pd - par.eta_dc * u)
            check("%s / %s: metrics (H2, Eq.24, Eq.25) reproduced, limits respected, SOC follows Eq.9" % (cyc, nm),
                  ok and lim and dev < 1e-12 and brake.min() > -1e-9,
                  "eq H2 %.2f g" % (h2 + corr))
            eq[nm] = h2 + corr
            rows.append((cyc, nm, float(tr["soc"][-1]), h2, corr, h2 + corr, mspv, m["dp_objective_J"]))
        check("%s: DP has the lowest equivalent H2" % cyc, all(eq["DP"] <= eq[k] for k in eq))
    print("     paper Table 2 (US06, DP): final SOC 0.659, H2 215.41 g, MSPV 3.817 kW^2; ours differs by %+.1f %% in equivalent H2"
          % (100 * (rows[0][5] / 215.408 - 1)))
    check("US06 DP equivalent H2 within 15 % of the paper's Table 2", abs(rows[0][5] / 215.408 - 1) < 0.15)
    print("\n     %-6s %-15s %9s %9s %8s %9s %8s %9s" % ("cycle", "strategy", "final SOC", "H2 g", "corr g", "eq H2 g", "MSPV", "J"))
    for r in rows:
        print("     %-6s %-15s %9.4f %9.2f %8.2f %9.2f %8.3f %9.2f" % r)


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    t0 = time.perf_counter()
    part_a()
    ctx = part_b()
    part_c(ctx, n_random=4000 if quick else 20000, n_search=8000 if quick else 40000)
    part_d()
    part_e()
    bad = [n for n, ok in CHECKS if not ok]
    print("\n%d checks, %d failed%s   (%.0f s)" % (len(CHECKS), len(bad), (": " + "; ".join(bad)) if bad else "",
                                                time.perf_counter() - t0))
    sys.exit(1 if bad else 0)

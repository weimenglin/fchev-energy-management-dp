"""
dp_solver.py
============
Deterministic finite-horizon dynamic programming for the FCHEV power split
(Section 3.2 of the paper, Eqs. 11-13).

    stage   t = 0 .. N-1            (one stage per second of the driving cycle)
    state   x_t = [SOC_t, P_fc,t-1] (SOC grid  x  previous fuel-cell power grid)
    action  u_t = P_fc,t            (same grid as P_fc,t-1)
    dynamics   SOC_{t+1} = SOC_t - I_bat(SOC_t, P_dem,t - eta_dc*u_t)*dt/(3600 Q)
               P_fc,t    = u_t
    stage cost L = [mdot_H2(u_t) + lam_soc*max(0, SOC_ref - SOC_t)] * dt
    terminal   J_N = lam_term (SOC_N-SOC_ref)^2 + lam_low max(0, SOC_tmin-SOC_N)^2
    Bellman    J_t(x) = min_{u feasible} [ L(x,u) + J_{t+1}(f(x,u,t)) ]

Feasible actions U_t(x):   |u - P_fc,t-1| <= ramp limit        (Eq. 7)
                           pbat_min <= P_bat <= pbat_max
                           the battery can deliver P_bat (Eq. 8 real root)
                           soc_min <= SOC_{t+1} <= soc_max     (Eq. 10)
Infeasible (x,u) pairs get cost +inf.  (Only exception: charging a full battery
saturates SOC at soc_max, the surplus being dissipated; this never happens on
the optimal trajectories and is counted by run_all.py.)

Vectorisation trick that makes one EPA cycle solve in about a second:
the SOC transition and the hydrogen cost depend on (SOC_t, u_t) only, NOT on
P_fc,t-1.  The next state's second component is u_t itself, which lies on the
grid, so only the SOC dimension needs interpolation.  Therefore

    Q_t[i, k] = L(SOC_i, u_k) + interp_SOC( J_{t+1}[:, k] , SOC'(i,k) )     (ns x np)
    J_t[i, j] = min over k with |u_k - p_j| <= ramp of Q_t[i, k]            (sliding min)

The full (state x action) table has ns*np*np entries per stage; the ramp
constraint leaves only (2w+1) admissible actions per state, w = floor(ramp/dP).
"""
import time
import numpy as np
from fchev_model import (Params, soc_next, stage_cost, terminal_cost, fc_mdot)

INF = np.inf
BIG = 1.0e6      # stand-in for +inf inside the SOC interpolation (see _interp_cost)


def make_grids(par: Params, n_soc=101, n_pfc=101):
    soc_grid = np.linspace(par.soc_min, par.soc_max, n_soc)
    pfc_grid = np.linspace(0.0, par.pfc_max, n_pfc)
    return soc_grid, pfc_grid


def ramp_window(par: Params, pfc_grid):
    """Number of grid steps the fuel cell may move in one stage."""
    dp_ = pfc_grid[1] - pfc_grid[0]
    return int(np.floor(par.ramp * par.dt / dp_ + 1e-9))


def _interp_cost(j_next, soc_grid, soc_new, feasible):
    """Linear interpolation of J_{t+1}[:, k] at SOC'(i,k), column by column.

    j_next: (ns, np) cost-to-go of the next stage; soc_new, feasible: (ns, np).
    Infeasible (x,u) pairs return +inf.  When SOC' falls between a feasible and
    an infeasible grid node, the infeasible node enters the interpolation with
    the large finite value BIG instead of +inf.  Using +inf there would declare
    the whole cell infeasible and let the infeasible region grow by one SOC
    cell per stage ("boundary creep"), which destroys coarse-grid solutions.
    Limitation: next to the infeasible region the table can therefore hold a large
    finite cost (order of 1e5-1e6) for a state that is in fact infeasible (this does
    happen near SOC = 0.30 on the EPA cycles).  Such values act as a penalty; the
    reported forward trajectories never come near them, and the forward pass raises
    an error if no feasible action is left."""
    ns = len(soc_grid)
    ds = soc_grid[1] - soc_grid[0]
    pos = (np.where(feasible, soc_new, soc_grid[0]) - soc_grid[0]) / ds
    pos = np.clip(pos, 0.0, ns - 1.0)
    lo = np.minimum(pos.astype(np.int64), ns - 2)
    w = pos - lo                                     # weight of the upper node
    cols = np.broadcast_to(np.arange(j_next.shape[1]), lo.shape)
    j_lo = np.minimum(j_next[lo, cols], BIG)
    j_hi = np.minimum(j_next[lo + 1, cols], BIG)
    val = (1.0 - w) * j_lo + w * j_hi
    return np.where(feasible, val, INF)


def _q_table(soc, pfc_grid, p_dem_t, j_next, soc_grid, par: Params):
    """Q_t[i,k] for an array of SOC values `soc` (ns,) and all grid actions."""
    s = soc[:, None]
    u = pfc_grid[None, :]
    p_bat = p_dem_t - par.eta_dc * u                              # Eq. 3
    p_bat_full = np.broadcast_to(p_bat, (len(soc), len(pfc_grid)))
    s_new, ok = soc_next(s, p_bat_full, par)                      # Eqs. 8-9
    tol = 1e-9
    # Upper SOC bound: charging power that a full battery cannot take is
    # dissipated (friction brakes), i.e. SOC saturates at soc_max.  Without this
    # the +inf region would creep one SOC cell per braking step (the well-known
    # "boundary" artefact of grid DP), because P_fc >= 0 cannot cancel regen.
    s_new = np.where(p_bat_full < 0, np.minimum(s_new, par.soc_max), s_new)
    feas = (ok & (p_bat_full >= par.pbat_min - tol) & (p_bat_full <= par.pbat_max + tol)
            & (s_new >= par.soc_min - tol) & (s_new <= par.soc_max + tol)
            & (u >= par.pfc_min - tol))
    cost = stage_cost(s, u, par)                                  # Eq. 12
    q = cost + _interp_cost(j_next, soc_grid, s_new, feas)
    return q, s_new, p_bat_full


def _sliding_min(q, w):
    """J[i,j] = min_{|k-j|<=w} q[i,k]  and the arg-min index k."""
    ns, npf = q.shape
    if w >= npf - 1:
        k = np.argmin(q, axis=1)
        return (np.repeat(q[np.arange(ns), k][:, None], npf, 1),
                np.repeat(k[:, None], npf, 1))
    pad = np.full((ns, w), INF)
    qp = np.concatenate([pad, q, pad], axis=1)
    # windows[i, j, :] = q[i, j-w .. j+w]
    win = np.lib.stride_tricks.sliding_window_view(qp, 2 * w + 1, axis=1)
    rel = np.argmin(win, axis=2)
    j = np.take_along_axis(win, rel[:, :, None], axis=2)[:, :, 0]
    return j, rel + np.arange(npf)[None, :] - w


def solve_dp(p_dem, par: Params, n_soc=101, n_pfc=101, keep_tables=True):
    """Backward recursion.  Returns a dict with grids, the cost-to-go tables
    J[t] (N+1, ns, np) and size statistics.  Action tables are not stored:
    forward_simulate() repeats the minimisation at the actual SOC."""
    t0 = time.perf_counter()
    soc_grid, pfc_grid = make_grids(par, n_soc, n_pfc)
    n = len(p_dem)
    w = ramp_window(par, pfc_grid)
    j_next = np.repeat(terminal_cost(soc_grid, par)[:, None], n_pfc, axis=1)   # Eq. 13
    j_all = np.empty((n + 1, n_soc, n_pfc), dtype=np.float64) if keep_tables else None
    if keep_tables:
        j_all[n] = j_next
    feasible_pairs = 0
    for t in range(n - 1, -1, -1):                                # Eq. 11
        q, _, _ = _q_table(soc_grid, pfc_grid, p_dem[t], j_next, soc_grid, par)
        j_t, _ = _sliding_min(q, w)
        j_t = np.where(j_t >= BIG, INF, j_t)      # states with no feasible successor
        feasible_pairs += int((q < BIG).sum())
        j_next = j_t
        if keep_tables:
            j_all[t] = j_t
    runtime = time.perf_counter() - t0
    per_state = min(2 * w + 1, n_pfc)
    # exact number of ramp-admissible (p_prev, u) pairs on the grid
    idx = np.arange(n_pfc)
    ramp_pairs = int((np.abs(idx[:, None] - idx[None, :]) <= w).sum())
    return {
        "soc_grid": soc_grid, "pfc_grid": pfc_grid, "J": j_all, "J0": j_next,
        "ramp_window": w, "runtime_s": runtime, "n_stages": n,
        "n_states": n_soc * n_pfc,
        "evals_full": int(n_soc * n_pfc * n_pfc * n),            # states x actions x stages
        "evals_ramp_pruned": int(n_soc * ramp_pairs * n),
        "evals_computed": int(n_soc * n_pfc * n),                 # Q-table entries actually built
        "actions_per_state_max": per_state,
        "feasible_q_entries": feasible_pairs,
    }


def forward_simulate(sol, p_dem, par: Params, soc0=None, pfc_prev0=None):
    """Forward pass from the initial state.  The SOC evolves continuously (it is
    NOT snapped to the grid); at every step the Bellman minimisation is repeated
    at the actual SOC using the stored cost-to-go J_{t+1} (linear interpolation)."""
    soc_grid, pfc_grid, j_all = sol["soc_grid"], sol["pfc_grid"], sol["J"]
    n = len(p_dem)
    soc = np.empty(n + 1)
    soc[0] = par.soc0 if soc0 is None else soc0
    p_prev = par.pfc_prev0 if pfc_prev0 is None else pfc_prev0
    p_fc = np.empty(n)
    p_bat = np.empty(n)
    max_step = par.ramp * par.dt + 1e-9
    for t in range(n):
        q, s_new, pb = _q_table(soc[t:t + 1], pfc_grid, p_dem[t],
                                j_all[t + 1].astype(np.float64), soc_grid, par)
        q = np.where(np.abs(pfc_grid - p_prev) <= max_step, q[0], INF)   # ramp constraint (Eq. 7)
        k = int(np.argmin(q))
        if not np.isfinite(q[k]):
            raise RuntimeError("no feasible action at t=%d (SOC=%.4f)" % (t, soc[t]))
        p_fc[t] = pfc_grid[k]
        p_bat[t] = pb[0, k]
        soc[t + 1] = s_new[0, k]
        p_prev = pfc_grid[k]
    return {"p_fc": p_fc, "p_bat": p_bat, "soc": soc}


def brute_force(p_dem, par: Params, soc_levels, pfc_levels, soc0, p_prev0):
    """Exhaustive enumeration of every action sequence on a tiny instance,
    with the same transition as the DP (including SOC saturation of a full battery)
    but without interpolation: SOC is simulated exactly and stage and terminal
    costs are summed.  Used to validate the
    DP on a problem small enough to enumerate (see run_all.py self-check)."""
    import itertools
    best = (INF, None)
    n = len(p_dem)
    count = 0
    for seq in itertools.product(range(len(pfc_levels)), repeat=n):
        s, prev, cost, ok = soc0, p_prev0, 0.0, True
        for t, k in enumerate(seq):
            u = pfc_levels[k]
            if u < par.pfc_min - 1e-9 or abs(u - prev) > par.ramp * par.dt + 1e-9:
                ok = False
                break
            pb = p_dem[t] - par.eta_dc * u
            s2, f = soc_next(s, pb, par)
            if pb < 0:
                s2 = min(float(s2), par.soc_max)          # full battery: surplus dissipated
            if (not f) or pb < par.pbat_min or pb > par.pbat_max or s2 < par.soc_min or s2 > par.soc_max:
                ok = False
                break
            cost += float(stage_cost(s, u, par))
            s, prev = float(s2), u
        count += 1
        if ok:
            cost += float(terminal_cost(s, par))
            if cost < best[0]:
                best = (cost, [pfc_levels[k] for k in seq])
    return best[0], best[1], count

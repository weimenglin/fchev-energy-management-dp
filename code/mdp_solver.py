"""
mdp_solver.py
=============
Traditional dynamic programming for the paper's ONLINE problem (future demand is
unknown), without Q-learning or neural networks: an infinite-horizon discounted
Markov decision process solved by value iteration.

    state    s = (SOC, w, P_fc,prev)    w = demand bin (option: speed bin x demand bin)
    action   u = P_fc                   |u - P_fc,prev| <= ramp limit
    cost     c = [mdot_H2(u) + lam_soc*max(0, SOC_ref - SOC)]*dt   (Eq. 12)
                 + PENALTY if a hard battery/SOC limit would be violated
    dynamics SOC' = SOC - I_bat*dt/(3600 Q)      (deterministic, Eqs. 3, 8, 9)
             w'  ~ p(w'|w)                      (counted on the training cycles)
    Bellman  V(s) = min_u { c(s,u) + gamma * sum_w' p(w'|w) V(SOC', w', u) }

gamma = 0.99 and the basic stage cost are the paper's own IQL settings.  The problem is
similar to, but NOT identical with, the paper's IQL: IQL ends each cycle (d = 1, Eq. 19), has
five inputs, no violation penalty, and learns from DP demonstrations with expectile and
advantage-weighted regression.  Comparisons with IQL are therefore between two complete
methods, not a test of one removed ingredient.

The controller is assumed to MEASURE the current demand w (DC-bus power).  In this simulation
the demand is computed offline from the speed trace with a central difference.

An action that violates a hard limit (SOC < 0.30, battery power > 100 kW) is not
given +inf (with random demand no policy can exclude it with certainty) but a
penalty of PENALTY grams per step.  Battery power is then cut to 100 kW, and a SOC
outside its range is clipped to the bound, so that the next state is defined.
"""
import time
import numpy as np
from scipy.ndimage import minimum_filter1d
from fchev_model import Params, soc_next, stage_cost
from dp_solver import ramp_window

DV, DP = 2.5, 4.0        # bin widths: speed [m/s], demand [kW]
PENALTY = 1000.0


class DemandChain:
    """Markov chain of (speed, demand) bins, estimated by counting transitions."""

    def __init__(self, cycles, use_speed=False, dp=DP):
        """cycles: list of (v_t, P_dem,t) arrays, one pair per driving cycle."""
        self.use_speed, self.dp = use_speed, dp
        seqs = [self.key(v, p) for v, p in cycles]
        keys, inv = np.unique(np.concatenate(seqs), axis=0, return_inverse=True)
        inv = inv.ravel()
        self.keys, self.n = keys, len(keys)
        cnt = np.zeros((self.n, self.n))
        pos = 0
        for q in seqs:
            i = inv[pos:pos + len(q)]
            np.add.at(cnt, (i[:-1], i[1:]), 1.0)
            pos += len(q)
        empty = cnt.sum(1) == 0
        cnt[empty, empty.nonzero()[0]] = 1.0            # bin seen only at a cycle's end: stay
        self.counts = cnt
        self.P = cnt / cnt.sum(1, keepdims=True)
        p_all = np.concatenate([p for _, p in cycles])
        num = np.bincount(inv, weights=p_all, minlength=self.n)
        self.visits = np.bincount(inv, minlength=self.n)
        self.p_rep = num / self.visits                  # mean demand of the bin [kW]

    def key(self, v, p):
        v, p = np.atleast_1d(v), np.atleast_1d(p)
        kv = np.where(v < 0.1, 0, 1 + np.floor(v / DV)).astype(int)
        kp = np.round(p / self.dp).astype(int)
        return np.stack([kv if self.use_speed else 0 * kv, kp], 1)

    def lookup(self, v, p):
        """Bin of (v, p); an unseen bin is replaced by the nearest visited one."""
        k = self.key(v, p)[0]
        d = np.abs(self.keys - k).sum(1)
        i = int(np.argmin(d))
        return i, bool(d[i] == 0)


def _step(soc, p_dem, u, par):
    """SOC after one step and a flag for violated hard limits (arrays)."""
    pb = np.maximum(p_dem - par.eta_dc * u, par.pbat_min)      # brakes take the rest
    s2, ok = soc_next(soc, np.minimum(pb, par.pbat_max), par)
    bad = (~ok) | (pb > par.pbat_max + 1e-9) | (s2 < par.soc_min - 1e-12)
    return np.clip(s2, par.soc_min, par.soc_max), bad


def value_iteration(chain, par: Params, gamma=0.99, n_soc=61, n_pfc=101, eps=0.1, max_iter=5000):
    """Course algorithm: v_{n+1} = L v_n until ||v_{n+1}-v_n|| < eps(1-gamma)/(2 gamma)."""
    t0 = time.perf_counter()
    soc = np.linspace(par.soc_min, par.soc_max, n_soc)
    u = np.linspace(0.0, par.pfc_max, n_pfc)
    w = ramp_window(par, u)
    S, D, U = soc[:, None, None], chain.p_rep[None, :, None], u[None, None, :]
    s2, bad = _step(np.broadcast_to(S, (n_soc, chain.n, n_pfc)), D, U, par)
    cost = stage_cost(S, U, par) + PENALTY * bad
    pos = (s2 - soc[0]) / (soc[1] - soc[0])
    lo = np.minimum(pos.astype(np.int64), n_soc - 2)
    wt = pos - lo
    base = (np.arange(chain.n)[None, :, None] * n_pfc + np.arange(n_pfc)[None, None, :])
    ilo = lo * chain.n * n_pfc + base
    ihi = ilo + chain.n * n_pfc
    P = chain.P
    v = np.zeros((n_soc, chain.n, n_pfc))
    tol = eps * (1 - gamma) / (2 * gamma)
    hist = []
    for it in range(1, max_iter + 1):
        ev = np.matmul(P, v)                                   # sum_w' p(w'|w) V(., w', u)
        r = ev.ravel()
        q = cost + gamma * ((1 - wt) * r[ilo] + wt * r[ihi])
        v_new = minimum_filter1d(q, 2 * w + 1, axis=2, mode="constant", cval=np.inf)
        d = float(np.abs(v_new - v).max())
        hist.append(d)
        v = v_new
        if d < tol:
            break
    return {"V": v, "EV": np.matmul(chain.P, v), "soc": soc, "u": u, "gamma": gamma,
            "iterations": it, "converged": d < tol, "residuals": hist, "tol": tol,
            "runtime_s": time.perf_counter() - t0, "n_states": int(v.size), "ramp_window": w}


def run_policy(sol, chain, v, p_dem, par: Params):
    """Drive a cycle.  At second t the controller sees v_t, P_dem,t, SOC_t and
    P_fc,t-1 only, and takes the greedy action of the converged value function."""
    n = len(p_dem)
    soc = np.empty(n + 1)
    soc[0] = par.soc0
    pf, pb = np.empty(n), np.empty(n)
    prev = par.pfc_prev0
    grid, u = sol["soc"], sol["u"]
    unseen = viol = 0
    for t in range(n):
        i, seen = chain.lookup(v[t], p_dem[t])
        unseen += not seen
        s2, bad = _step(np.full(len(u), soc[t]), p_dem[t], u, par)
        pos = (s2 - grid[0]) / (grid[1] - grid[0])
        lo = np.minimum(pos.astype(int), len(grid) - 2)
        wt = pos - lo
        k = np.arange(len(u))
        q = (stage_cost(soc[t], u, par) + PENALTY * bad
             + sol["gamma"] * ((1 - wt) * sol["EV"][lo, i, k] + wt * sol["EV"][lo + 1, i, k]))
        q = np.where(np.abs(u - prev) <= par.ramp * par.dt + 1e-9, q, np.inf)
        a = int(np.argmin(q))
        viol += bool(bad[a])
        pf[t] = prev = u[a]
        soc[t + 1] = s2[a]
        pb[t] = max(p_dem[t] - par.eta_dc * u[a], par.pbat_min)
    return {"p_fc": pf, "p_bat": pb, "soc": soc, "unseen_pct": 100.0 * unseen / n, "violations": viol}

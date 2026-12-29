"""Independent checks of the MDP study.  python3 verify_mdp.py  (exit 0 = all passed)"""
import json
import os
import numpy as np
from paper_data import TRAIN, TEST, cycle
from fchev_model import Params, stage_cost, fc_mdot, soc_correction
from mdp_solver import DemandChain, _step, PENALTY, value_iteration

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "mdp_results.json")))
Z = np.load(os.path.join(HERE, "mdp_solution.npz"))
par, fails = Params(), []


def ok(name, cond, note=""):
    print("%s  %s  %s" % ("PASS" if cond else "FAIL", name, note))
    if not cond:
        fails.append(name)


P, V, EV, sg, u, pr = (Z[k] for k in ("P", "V", "EV", "soc", "u", "p_rep"))
n = R["train_samples"]
ok("training samples match the paper within 1", abs(n - 4866) <= 1, "%d vs 4866" % n)

# 1. transition matrix, recounted with a plain loop
cnt = {}
for c in TRAIN:
    b = [int(np.round(x / 4.0)) for x in cycle(c)["pd"]]
    for i, j in zip(b[:-1], b[1:]):
        cnt[i, j] = cnt.get((i, j), 0) + 1
keys = [int(k[1]) for k in Z["keys"]]
C = np.array([[cnt.get((i, j), 0) for j in keys] for i in keys], float)
ok("transition counts equal a hand-written recount", np.array_equal(C, Z["counts"]))
ok("rows of P sum to 1", np.allclose(P.sum(1), 1))

# 2. Bellman equation at random states, scalar code
rng = np.random.default_rng(1)
err = 0.0
for _ in range(300):
    i, w, j = rng.integers(len(sg)), rng.integers(len(pr)), rng.integers(len(u))
    best = np.inf
    for k in range(len(u)):
        if abs(u[k] - u[j]) > par.ramp + 1e-9:
            continue
        s2, bad = _step(np.array(sg[i]), pr[w], u[k], par)
        nxt = sum(P[w, x] * np.interp(s2, sg, V[:, x, k]) for x in range(len(pr)) if P[w, x] > 0)
        best = min(best, float(stage_cost(sg[i], u[k], par)) + PENALTY * float(bad) + 0.99 * nxt)
    err = max(err, abs(best - V[i, w, j]))
ok("Bellman equation holds at 300 random states", err < 5e-3, "max error %.1e g" % err)

# 3. value iteration = policy iteration on a small instance (exact linear solve)
small = DemandChain([(cycle("CCBC")["vt"], cycle("CCBC")["pd"])], dp=8.0)
s = value_iteration(small, par, 0.9, n_soc=7, n_pfc=16, eps=1e-3)
ns, nw, nu = s["V"].shape
g, uu = s["soc"], s["u"]
pol = np.tile(np.arange(nu), (ns, nw, 1))


def row(i, w, k):
    s2, bad = _step(np.array(g[i]), small.p_rep[w], uu[k], par)
    x = (s2 - g[0]) / (g[1] - g[0])
    lo = min(int(x), ns - 2)
    r = np.zeros((ns, nw, nu))
    r[lo, :, k] += (1 - (x - lo)) * small.P[w]
    r[lo + 1, :, k] += (x - lo) * small.P[w]
    return float(stage_cost(g[i], uu[k], par)) + PENALTY * float(bad), r.ravel()


tab = {(i, w, k): row(i, w, k) for i in range(ns) for w in range(nw) for k in range(nu)}
for it in range(50):
    A, b = np.eye(ns * nw * nu), np.zeros(ns * nw * nu)
    for q, (i, w, j) in enumerate(np.ndindex(ns, nw, nu)):
        c, r = tab[i, w, pol[i, w, j]]
        A[q] -= 0.9 * r
        b[q] = c
    v = np.linalg.solve(A, b)
    new = pol.copy()
    for i, w, j in np.ndindex(ns, nw, nu):
        ks = [k for k in range(nu) if abs(uu[k] - uu[j]) <= par.ramp + 1e-9]
        qs = [tab[i, w, k][0] + 0.9 * tab[i, w, k][1] @ v for k in ks]
        if min(qs) < tab[i, w, pol[i, w, j]][0] + 0.9 * tab[i, w, pol[i, w, j]][1] @ v - 1e-9:
            new[i, w, j] = ks[int(np.argmin(qs))]
    if np.array_equal(new, pol):
        break
    pol = new
d = np.abs(v - s["V"].ravel()).max()
ok("value iteration = policy iteration (%d states, %d improvements)" % (v.size, it), d < 0.01, "max diff %.1e g" % d)

# 4. Monte Carlo: average discounted cost of the policy against V(s0), and against the rule
M, T = 1500, 1000
w0 = keys.index(0)
cum = P.cumsum(1)
cum[:, -1] = 1.0
U = rng.random((T, M))
k = np.arange(len(u))


def simulate(policy):
    w, soc, prev, tot, mem = np.full(M, w0), np.full(M, 0.65), np.zeros(M), np.zeros(M), {}
    for t in range(T):
        x = policy(soc, w, prev, mem)
        s2, bad = _step(soc, pr[w], x, par)
        tot += 0.99 ** t * (stage_cost(soc, x, par) + PENALTY * bad)
        soc, prev, w = s2, x, (cum[w] < U[t][:, None]).sum(1)
    return tot.mean(), tot.std() / M ** 0.5


def mdp(soc, w, prev, mem):
    s2, bad = _step(soc[:, None], pr[w][:, None], u[None], par)
    x = (s2 - sg[0]) / (sg[1] - sg[0])
    lo = np.minimum(x.astype(int), len(sg) - 2)
    q = (stage_cost(soc[:, None], u[None], par) + PENALTY * bad
         + 0.99 * ((1 - x + lo) * EV[lo, w[:, None], k] + (x - lo) * EV[lo + 1, w[:, None], k]))
    return u[np.where(np.abs(u[None] - prev[:, None]) <= par.ramp + 1e-9, q, np.inf).argmin(1)]


def rule(soc, w, prev, mem):                              # same rule as baselines.rule_based
    e, on = mem.setdefault("e", np.zeros(M)), mem.setdefault("on", np.ones(M, bool))
    e += (np.maximum(pr[w], 0) - e) / 20.0
    x = e / par.eta_dc + 150.0 * (0.68 - soc)
    on[:] = np.where(on, ~((x < 5) & (soc > 0.72)), (soc < 0.66) | (x > 10))
    return np.clip(np.clip(np.where(on, np.maximum(x, 5), 0), prev - 4, prev + 4), 0, 60)


v0 = float(np.interp(0.65, sg, V[:, w0, 0]))
a, b = simulate(mdp), simulate(rule)
ok("simulated cost of the policy agrees with V(s0)", abs(a[0] - v0) < 3 * a[1] + 0.05 * v0,
   "V %.2f, simulated %.2f +- %.2f" % (v0, a[0], a[1]))
ok("MDP beats the rule on its own objective", a[0] + 3 * a[1] < b[0] - 3 * b[1], "%.2f vs %.2f" % (a[0], b[0]))

# 5. re-integrate both test cycles from the stored fuel-cell power
for c in TEST:
    pd = cycle(c)["pd"]
    f, soc = Z[c + "_p_fc"], Z[c + "_soc"]
    x = 0.65
    from fchev_model import bat_voc, bat_r
    for t in range(len(pd)):
        pb = max(pd[t] - 0.95 * f[t], -70.0)
        vo, r = float(bat_voc(x)), float(bat_r(x, pb))
        x = min(0.9, x - (vo - (vo * vo - 4 * r * pb * 1000) ** 0.5) / (2 * r) / 21600.0)
    m = R["variants"]["main"]["cycles"][c]
    ok(c + ": SOC re-integration", abs(x - soc[-1]) < 1e-9)
    ok(c + ": equivalent hydrogen", abs(fc_mdot(f, par).sum() + soc_correction(x, par) - m["h2_equiv_g"]) < 1e-6,
       "%.2f g" % m["h2_equiv_g"])
    ok(c + ": limits", np.abs(np.diff(np.r_[0, f])).max() <= 4 + 1e-9 and f.min() >= 0 and f.max() <= 60
       and soc.min() >= 0.3 and Z[c + "_p_bat"].max() <= 100 and m["violations"] == 0)
json.dump({"V0": v0, "mc_mdp": a, "mc_rule": b}, open(os.path.join(HERE, "mdp_monte_carlo.json"), "w"))
print("%d failed" % len(fails))
raise SystemExit(bool(fails))

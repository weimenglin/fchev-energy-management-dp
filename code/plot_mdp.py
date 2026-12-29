"""Figures of the MDP study (reads mdp_results.json, mdp_solution.npz, dp_trajectories.npz)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import run_all                                             # shared style (rcParams)
from fchev_model import Params, load_cycle, stage_cost
from paper_data import TRAIN, TEST, cycle, speed
from mdp_solver import _step

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "mdp_results.json")))
Z = np.load(os.path.join(HERE, "mdp_solution.npz"))
D = np.load(os.path.join(HERE, "dp_trajectories.npz"))
NAVY, TEAL, ORANGE, RED, GREY = "#14335c", "#0b7f7a", "#d97706", "#c0392b", "#8a94a0"
SDP, DDP = "MDP", "DP"                                     # names used in the figures (report)


def save(fig, name):
    """The slides call the two models stochastic / deterministic DP; those versions are saved as deck_*.png."""
    run_all.save(fig, name if SDP == "MDP" else name.replace("fig_mdp_", "deck_"))


def cycles():
    fig, ax = plt.subplots(3, 2, figsize=(11, 8.2), constrained_layout=True)
    src = {"ARTEMIS Urban": "read from Fig. 6", "FTP-75": "EPA file", "CCBC": "read from Fig. 6", "HWFET": "EPA file",
           "Cycle I": "US06, EPA file", "Cycle II": "GPS trip, read from Fig. 8b"}
    for a, n in zip(ax.ravel(), TRAIN + TEST):
        v = speed(n)
        a.plot(np.arange(len(v)), v, color=TEAL if n in TRAIN else ORANGE, lw=1.3)
        if SDP == "MDP":
            a.set_title("%s: %s (%s)" % ("Train" if n in TRAIN else "Test", n, src[n]), fontsize=13)
        else:                                              # slides: short and large, sources are in the text
            a.set_title({"Cycle I": "Test: Cycle I (US06)", "Cycle II": "Test: Cycle II (road)"}.get(n, "Train: " + n), fontsize=20)
            a.tick_params(labelsize=15)
        a.set_ylim(0, 38)
        a.set_ylabel("m/s")
    for a in ax[-1]:
        a.set_xlabel("time [s]")
    save(fig, "fig_mdp_cycles.png")


def transition():
    P, pr = Z["P"], Z["p_rep"]
    k = Z["keys"][:, 1] * 4
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    im = ax.imshow(np.where(P > 0, P, np.nan), origin="lower", cmap="YlGnBu", vmin=0, vmax=1, aspect="equal")
    ax.set_xticks(range(0, len(k), 2), k[::2])
    ax.set_yticks(range(0, len(k), 2), k[::2])
    ax.set_xlabel("demand next second [kW]")
    ax.set_ylabel("demand this second [kW]")
    ax.grid(False)
    fig.colorbar(im, label="transition probability", shrink=0.85)
    fig.tight_layout()
    save(fig, "fig_mdp_transition.png")


def convergence():
    r = Z["residuals"]
    fig, ax = plt.subplots(figsize=(7.2, 5), constrained_layout=True)
    ax.semilogy(np.arange(1, len(r) + 1), r, color=NAVY)
    tol = R["variants"]["main"]["info"]["tol"]
    ax.axhline(tol, color=RED, ls="--", lw=1.5)
    ax.text(len(r) * 0.03, tol * 1.35, "stopping tolerance", color=RED)
    ax.set_xlabel("iteration n")
    ax.set_ylabel(r"max $|V_n-V_{n-1}|$  [g]")
    save(fig, "fig_mdp_convergence.png")


def policy():
    """Fuel-cell power the MDP wants at (SOC, demand) when the ramp limit is ignored for one step."""
    par, sg, u, EV, pr = Params(), Z["soc"], Z["u"], Z["EV"], Z["p_rep"]
    s = np.linspace(0.45, 0.80, 71)
    A = np.zeros((len(s), len(pr)))
    k = np.arange(len(u))
    for i, x in enumerate(s):
        for w in range(len(pr)):
            s2, bad = _step(np.full(len(u), x), pr[w], u, par)
            pos = (s2 - sg[0]) / (sg[1] - sg[0])
            lo = np.minimum(pos.astype(int), len(sg) - 2)
            q = stage_cost(x, u, par) + 1000 * bad + 0.99 * ((1 - pos + lo) * EV[lo, w, k] + (pos - lo) * EV[lo + 1, w, k])
            A[i, w] = u[np.argmin(q)]
    kk = Z["keys"][:, 1] * 4
    fig, ax = plt.subplots(figsize=(8, 5.6), constrained_layout=True)
    im = ax.pcolormesh(kk, s, A, cmap="viridis", shading="nearest", vmin=0, vmax=60)
    ax.axhline(0.65, color="white", ls="--", lw=2)
    ax.text(kk[0], 0.658, " SOC reference 0.65", color="white", fontsize=13)
    ax.set_xlabel("power demand now [kW]")
    ax.set_ylabel("battery SOC now")
    ax.grid(False)
    fig.colorbar(im, label="power the %s wants from the fuel cell [kW]" % SDP if SDP == "MDP" else "fuel-cell power wanted by stochastic DP [kW]")
    save(fig, "fig_mdp_policy.png")
    ds, dw = np.diff(A, axis=0), np.diff(A, axis=1)
    return {"share_nonincreasing_in_soc": float((ds <= 1e-9).mean()), "share_nondecreasing_in_demand": float((dw >= -1e-9).mean())}


def trajectory(n, name, xlim=None):
    c = cycle(n)
    t = np.arange(len(c["pd"]))
    fig, ax = plt.subplots(2, 1, figsize=(8.6, 4.7), sharex=True, constrained_layout=True, height_ratios=[1.35, 1])
    ax[0].plot(t, c["pd"], color=GREY, lw=0.9, alpha=0.75, label="demand")
    ax[0].plot(t, Z[n + "_p_fc"], color=ORANGE, lw=1.5, label="fuel cell, MDP (no future)" if SDP == "MDP" else SDP)
    ax[0].plot(t, D[n + "_p_fc"], color=NAVY, lw=1.5, label="fuel cell, DP (knows future)" if SDP == "MDP" else DDP)
    ax[0].set_ylabel("power [kW]")
    ax[0].legend(ncols=3, loc="upper center", bbox_to_anchor=(0.48, 1.28 if SDP == "MDP" else 1.36), frameon=False, fontsize=12.5 if SDP == "MDP" else 20, columnspacing=1.0, handlelength=1.4)
    ax[1].plot(Z[n + "_soc"], color=ORANGE)
    ax[1].plot(D[n + "_soc"], color=NAVY)
    ax[1].axhline(0.65, color=GREY, ls="--", lw=1.2)
    ax[1].set_ylabel("battery SOC")
    ax[1].set_xlabel("time [s]")
    if SDP != "MDP":                                       # slides: larger text
        for a in ax:
            a.tick_params(labelsize=16)
            a.yaxis.label.set_size(17)
        ax[1].xaxis.label.set_size(17)
    if xlim:
        ax[1].set_xlim(*xlim)
    save(fig, name)


def dp_only():
    c = cycle("Cycle I")
    t = np.arange(len(c["pd"]))
    fig, ax = plt.subplots(2, 1, figsize=(8.6, 5.0), sharex=True, constrained_layout=True, height_ratios=[1.5, 1])
    ax[0].plot(t, c["pd"], color=GREY, lw=1.0, ls=":", label="demand")
    ax[0].plot(t, D["Cycle I_p_bat"], color=RED, lw=1.0, label="battery")
    ax[0].plot(t, D["Cycle I_p_fc"], color=NAVY, lw=2.4, label="fuel cell")
    ax[0].set_ylabel("power [kW]")
    ax[0].legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    ax[1].plot(D["Cycle I_soc"], color=NAVY)
    ax[1].axhline(0.65, color=GREY, ls="--", lw=1.2)
    ax[1].set_ylabel("battery SOC")
    ax[1].set_xlabel("time [s]")
    save(fig, "fig_mdp_dp_only.png")


def gap_bars():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, constrained_layout=True)
    for a, n in zip(ax, TEST):
        pa, ref, m = R["paper"][n], R["reference"][n], R["variants"]["main"]["cycles"][n]
        lab = ["IQL\n(paper)", "BC\n(paper)", "Fuzzy rules\n(paper)", "MDP\n(ours)", "Rule-based\n(ours)"]
        val = [pa["IQL"]["extra_vs_dp_pct"], pa["BC"]["extra_vs_dp_pct"], pa["FR"]["extra_vs_dp_pct"],
               m["extra_vs_dp_pct"], ref["Rule-based"]["extra_vs_dp_pct"]]
        b = a.bar(lab, val, color=[TEAL, "#7fbdb9", "#b9d6d4", ORANGE, "#f0c48a"], width=0.68)
        a.bar_label(b, fmt="+%.1f%%", padding=3, fontsize=14, fontweight="bold")
        a.set_title(n + (" (US06)" if n == "Cycle I" else " (GPS trip)"))
        a.tick_params(axis="x", labelsize=11.5)
        a.grid(axis="x", visible=False)
        a.set_ylim(0, 18)
    ax[0].set_ylabel("extra equivalent H2 vs own DP [%]")
    save(fig, "fig_mdp_gap.png")


def gap_split():
    v = R["variants"]
    rows = {}
    for n in TEST:
        g = lambda k: v[k]["cycles"][n]["extra_vs_dp_pct"]
        a, b, c = g("main"), g("gamma 0.9995"), g("own statistics, gamma 0.9995")
        rows[n] = (a - b, b - c, c)
    fig, ax = plt.subplots(figsize=(9.4, 4.3), constrained_layout=True)
    lab = ["discounting (gamma 0.99 to 0.9995)", "training statistics differ from the test trip", "remaining gap: unknown future, objectives, approximations"]
    left = np.zeros(2)
    for i, col in enumerate((ORANGE, TEAL, NAVY)):
        x = np.array([rows[n][i] for n in TEST])
        b = ax.barh([1, 0], x, left=left, color=col, height=0.55, label=lab[i])
        ax.bar_label(b, fmt="%.1f", label_type="center", color="white", fontsize=15, fontweight="bold")
        left += x
    for y, t in zip((1, 0), left):
        ax.text(t + 0.1, y, "= %.1f%%" % t, va="center", fontsize=15, fontweight="bold")
    ax.set_yticks([1, 0], ["Cycle I\n(US06)", "Cycle II\n(GPS trip)"])
    ax.set_xlim(0, 8.8)
    ax.set_xlabel("extra equivalent H2 vs our %s [percentage points]" % DDP)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=12.5)
    save(fig, "fig_mdp_gap_split.png")
    return rows


def pipeline():
    """The paper's route and ours, side by side (own drawing)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 10); ax.set_ylim(0.2, 9.95); ax.axis("off")
    def box(x, y, w, t, col, fc="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, 1.35, boxstyle="round,pad=0.05,rounding_size=0.15", fc=col, ec=col))
        ax.text(x + w / 2, y + 0.68, t, ha="center", va="center", color=fc, fontsize=20, fontweight="bold")
    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2.6, color=GREY, mutation_scale=22))
    box(1.6, 8.4, 6.8, "4 training driving cycles", GREY)
    ax.text(0.3, 7.62, "Paper", ha="left", color=NAVY, fontsize=21, fontweight="bold")
    ax.text(9.7, 7.62, "Our project", ha="right", color=ORANGE, fontsize=21, fontweight="bold")
    for x, col, a, b, c in ((0.2, NAVY, ("DP expert solutions" if SDP == "MDP" else "Deterministic DP") + "\n(knows the future)", "Implicit Q-learning\n(neural networks)", "IQL policy"),
                            (5.5, ORANGE, "Count transitions\np(w'|w)", SDP[0].upper() + SDP[1:] + " +\nvalue iteration", SDP[0].upper() + SDP[1:] + " policy")):
        m = x + 2.15
        arrow(m + (0.6 if x < 3 else -0.6), 8.3, m + (0.6 if x < 3 else -0.6), 7.3)
        box(x, 5.8, 4.3, a, col); arrow(m, 5.7, m, 5.1)
        box(x, 3.65, 4.3, b, col); arrow(m, 3.55, m, 2.95)
        box(x, 1.5, 4.3, c, col)
    ax.text(5, 0.62, "Both are tested on Cycle I (US06) and Cycle II (road)", ha="center", fontsize=17.5, color=GREY, fontweight="bold")
    save(fig, "fig_mdp_pipeline.png")


def equations():
    for name, tex in (
            ("bellman", r"$V(s)=\min_{u\in U(s)}\left\{c(s,u)+\gamma\sum_{w'}p(w'|w)\,V(\mathrm{SOC}',w',u)\right\}$"),
            ("cost", r"$c(s,u)=\dot m_{H_2}(u)\,\Delta t+10\,\max(0,\,0.65-\mathrm{SOC})\,\Delta t+1000\cdot\mathbf{1}_{\mathrm{violation}}$"),
            ("prob", r"$p(w'|w)=\dfrac{\mathrm{count}(w\rightarrow w')}{\sum_j\mathrm{count}(w\rightarrow j)}$")):
        fig = plt.figure(figsize=(8.02, 0.95 if name != "prob" else 1.15))
        fig.text(0.0, 0.5, tex, fontsize=21 if name != "cost" else 18.5, va="center", math_fontfamily="cm")
        fig.savefig(os.path.join(run_all.FIG, "eq_mdp_%s.png" % name), dpi=200, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    equations()
    cycles(); transition(); convergence()
    mono = policy()
    trajectory("Cycle I", "fig_mdp_cycle1.png")
    trajectory("Cycle II", "fig_mdp_cycle2.png")
    dp_only(); pipeline()
    gap_bars()
    rows = gap_split()
    json.dump({"monotone": mono, "gap_split": rows}, open(os.path.join(HERE, "mdp_figures.json"), "w"), indent=1)
    print(mono, rows)
    SDP, DDP = "stochastic DP", "deterministic DP"         # the versions for the slides
    cycles()
    policy()
    trajectory("Cycle I", "fig_mdp_cycle1.png")
    trajectory("Cycle II", "fig_mdp_cycle2.png")
    pipeline()
    gap_split()

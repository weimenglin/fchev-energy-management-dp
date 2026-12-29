"""Does reading Cycle II off Fig. 8b bias the MDP-vs-DP gap?  Redraw FTP-75 + HWFET (true
speeds known) with the scale and stroke of Fig. 8b, digitise, and solve both versions."""
import json, os
import numpy as np
from digitise_cycles import redraw_as_fig8b, smooth
from fchev_model import Params, power_demand
from paper_data import TRAIN, speed, cycle
from mdp_solver import DemandChain, value_iteration, run_policy
from dp_solver import solve_dp, forward_simulate
from run_mdp import score

par = Params()
tr = [cycle(n) for n in TRAIN]
ch = DemandChain([(c["vt"], c["pd"]) for c in tr])
s = value_iteration(ch, par)
true = np.r_[speed("FTP-75"), speed("HWFET")]
out = {}
for name, v in (("true speeds", true), ("redrawn and digitised", smooth(redraw_as_fig8b(true), "3-tap"))):
    d = power_demand(v, par)
    c = {"v": v, "vt": d["v_mid"], "pd": d["p_dem"]}
    a = score(run_policy(s, ch, c["vt"], c["pd"], par), c, par)
    b = score(forward_simulate(solve_dp(c["pd"], par), c["pd"], par), c, par)
    out[name] = {"dp_g": b["h2_equiv_g"], "mdp_g": a["h2_equiv_g"], "gap_pct": 100 * (a["h2_equiv_g"] / b["h2_equiv_g"] - 1),
                 "mspv_mdp": a["mspv_kw2"], "mspv_dp": b["mspv_kw2"], "max_kw": float(c["pd"].max())}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "digitisation_effect.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

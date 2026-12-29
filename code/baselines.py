"""
baselines.py
============
Causal (non-DP) energy management strategies used as comparison baselines.
All of them see only the present demand and SOC (no knowledge of the future),
and all of them obey the same fuel-cell limits as the DP:
    0 <= P_fc <= pfc_max,   |P_fc,t - P_fc,t-1| <= ramp*dt.
Unlike the DP they are NOT restricted to the 0.6 kW action grid.

  load_following : P_fc tracks the demand, battery only covers what the
                   ramp limit / power limit leaves over.
  rule_based     : "power follower" rule set - low-pass filtered demand plus a
                   proportional SOC correction, with an on/off hysteresis and a
                   minimum on-power to stay out of the low-efficiency region.
  thermostat     : classic on/off (bang-bang) strategy - fuel cell runs at a
                   fixed power when SOC is low and is switched off when SOC is high.
"""
import numpy as np
from fchev_model import Params, soc_next


def _step(soc, p_fc_target, p_prev, p_dem_t, par: Params):
    """Apply ramp limit, power limits and the battery power window, then
    advance the battery by one step.  Returns (p_fc, p_bat, soc_next)."""
    lo = max(par.pfc_min, p_prev - par.ramp * par.dt)
    hi = min(par.pfc_max, p_prev + par.ramp * par.dt)
    p_fc = float(np.clip(p_fc_target, lo, hi))
    # keep the battery inside [pbat_min, pbat_max] if the ramp window allows it
    need = (p_dem_t - par.pbat_max) / par.eta_dc       # minimum FC power needed
    cap = (p_dem_t - par.pbat_min) / par.eta_dc        # maximum FC power absorbable
    p_fc = float(np.clip(max(p_fc, min(need, hi)), lo, max(lo, min(hi, cap))))
    p_bat = p_dem_t - par.eta_dc * p_fc
    # If the fuel cell cannot ramp down fast enough during hard braking, the
    # charging power would exceed the battery limit: the friction brakes take
    # the excess (less regeneration), so the battery limit is never violated.
    p_bat = max(p_bat, par.pbat_min)
    s, ok = soc_next(soc, p_bat, par)
    s = float(s)
    if not ok or p_bat > par.pbat_max + 1e-9 or s < par.soc_min - 1e-9:
        raise ValueError("baseline cannot meet the demand within the battery limits")
    if p_bat < 0:
        s = min(s, par.soc_max)                        # full battery: brakes take the rest
    return p_fc, p_bat, s


def _run(policy, p_dem, par: Params):
    n = len(p_dem)
    soc = np.empty(n + 1)
    soc[0] = par.soc0
    p_fc = np.empty(n)
    p_bat = np.empty(n)
    p_prev = par.pfc_prev0
    mem = {}
    for t in range(n):
        target = policy(t, soc[t], p_dem[t], p_prev, mem)
        p_fc[t], p_bat[t], soc[t + 1] = _step(soc[t], target, p_prev, p_dem[t], par)
        p_prev = p_fc[t]
    return {"p_fc": p_fc, "p_bat": p_bat, "soc": soc}


def load_following(p_dem, par: Params):
    """(b) Pure load following: the fuel cell tries to supply the whole demand."""
    def policy(t, soc, pd, p_prev, mem):
        return max(pd, 0.0) / par.eta_dc
    return _run(policy, p_dem, par)


def rule_based(p_dem, par: Params, tau=20.0, k_soc=150.0, soc_target=0.68,
               p_on_min=5.0, soc_off=0.72, soc_on=0.66):
    """(a) Rule-based power follower.
    target = EMA_tau(max(P_dem, 0))/eta_dc + k_soc*(soc_target - SOC)        [kW]
    Fuel cell is switched off when the target is small and SOC is high
    (SOC > soc_off) and switched on again when SOC < soc_on or the target is
    large; it starts in the on state; while on, the target before the ramp limit is
    at least p_on_min (poor efficiency below ~4 kW)."""
    alpha = par.dt / tau

    def policy(t, soc, pd, p_prev, mem):
        ema = mem.get("ema", 0.0)
        ema += alpha * (max(pd, 0.0) - ema)
        mem["ema"] = ema
        target = ema / par.eta_dc + k_soc * (soc_target - soc)
        on = mem.get("on", True)
        if on and target < p_on_min and soc > soc_off:
            on = False
        elif (not on) and (soc < soc_on or target > 2.0 * p_on_min):
            on = True
        mem["on"] = on
        return max(target, p_on_min) if on else 0.0
    return _run(policy, p_dem, par)


def thermostat(p_dem, par: Params, p_on=25.0, soc_lo=0.65, soc_hi=0.75, soc_emergency=0.50,
               p_assist=50.0):
    """(c) Thermostat (bang-bang): ON at p_on when SOC <= soc_lo, OFF when
    SOC >= soc_hi; full power if SOC ever falls below soc_emergency; whenever
    the demand exceeds p_assist the fuel cell is requested regardless of SOC so
    that the battery discharge limit is respected at demand peaks."""
    def policy(t, soc, pd, p_prev, mem):
        on = mem.get("on", True)
        if soc >= soc_hi:
            on = False
        elif soc <= soc_lo:
            on = True
        mem["on"] = on
        if soc < soc_emergency:
            return par.pfc_max
        if pd > p_assist:                 # peak-power assist rule
            return max(p_on, pd - p_assist)
        return p_on if on else 0.0
    return _run(policy, p_dem, par)


BASELINES = {
    "Rule-based": rule_based,
    "Load-following": load_following,
    "Thermostat": thermostat,
}

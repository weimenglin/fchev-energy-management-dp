"""
fchev_model.py
==============
Backward-facing model of the fuel cell hybrid electric vehicle (FCHEV) used in

    "Dynamic Programming-Guided Implicit Q-Learning for Energy Management of
     Fuel Cell Hybrid Electric Vehicles", Energies 2026, 19, 6101.

Everything that the paper specifies numerically (Table 1, Eqs. 1-3, 8-9, 12-13,
24-25) is used as published.  Everything the paper only shows as a FIGURE
(fuel-cell curve Fig. 3, battery curves Fig. 4, motor map Fig. 2) or does not
state at all (eta_dc, air density, ...) is an ASSUMPTION of this project and is
marked "ASSUMED" below.  Fig. 3 (3690x2503 px) and Fig. 4 (3732x2549 px)
were digitised from the raster images embedded in the PDF (pixel colour segmentation, axes calibrated
on the tick marks).

The drivetrain (wheel power -> DC-bus demand) is marked "CALIBRATED": the paper
does not tabulate its motor map, but it publishes the resulting P_dem trace for
US06 in Fig. 9a.  calibrate_demand.py digitises that trace and fits the two
unknown factors of Eq. 2 (traction efficiency, regeneration factor) to it by
least squares; a central difference of the speed trace fits best (the paper does
not state its scheme).  No hydrogen number was used in the fit.

Units: power in kW, hydrogen in g, time in s, speed in m/s, SOC in [0, 1].
"""
from dataclasses import dataclass, field
from typing import Optional
import os
import numpy as np

MPH_TO_MS = 0.44704
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CYCLE_FILES = {"US06": "us06col.txt", "UDDS": "uddscol.txt", "HWFET": "hwycol.txt"}

# --------------------------------------------------------------------------
# Digitised curves (ASSUMED: read off the paper's figures, not given as tables)
# --------------------------------------------------------------------------
# Fig. 3, blue curve: fuel-cell system efficiency vs net power [kW].
FC_EFF_KNOTS_P = np.r_[0.626, 0.808, 1.081, 1.49, 2.173, 2.924, 3.766,
                       np.arange(4, 20, 1.0), np.arange(20, 60.1, 2.0)]
FC_EFF_KNOTS_ETA = np.array([
    0.25, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50,
    0.5038, 0.5155, 0.5221, 0.5253, 0.5265, 0.5265, 0.5261, 0.5246, 0.5226,
    0.5207, 0.5184, 0.5153, 0.5130, 0.5103, 0.5076, 0.5046,
    0.5019, 0.4957, 0.4899, 0.4838, 0.4776, 0.4715, 0.4655, 0.4591, 0.4530,
    0.4466, 0.4403, 0.4341, 0.4272, 0.4210, 0.4141, 0.4074, 0.4003, 0.3933,
    0.3856, 0.3783, 0.3706])
# Fig. 3, red curve (H2 rate, g/s) at a few powers, kept only as a cross-check.
FC_H2_CHECK_P = np.array([1, 2, 4, 6, 10, 20, 30, 40, 50, 60.0])
FC_H2_CHECK_MDOT = np.array([0.0241, 0.0375, 0.0657, 0.0950, 0.1571, 0.3291,
                             0.5262, 0.7515, 1.0149, 1.3311])

# Fig. 4: battery pack open-circuit voltage and internal resistance vs SOC.
BAT_SOC_KNOTS = np.linspace(0.0, 1.0, 11)
BAT_VOC_KNOTS = np.array([312., 321., 330., 333., 338., 343., 348., 354., 361., 368., 372.])
BAT_RCHG_KNOTS = np.array([0.340, 0.320, 0.280, 0.225, 0.200, 0.195, 0.200, 0.222, 0.220, 0.211, 0.200])
BAT_RDIS_KNOTS = np.array([0.750, 0.560, 0.311, 0.229, 0.210, 0.201, 0.200, 0.200, 0.210, 0.220, 0.230])


@dataclass
class Params:
    # ---- Table 1 of the paper (GIVEN) ----
    m: float = 1800.0          # vehicle mass [kg]
    f_roll: float = 0.009      # rolling resistance coefficient
    cd: float = 0.371          # aerodynamic drag coefficient
    area: float = 2.37         # frontal area [m^2]
    dt: float = 1.0            # sampling interval [s]
    pfc_max: float = 60.0      # max fuel cell power [kW]
    ramp: float = 4.0          # max fuel cell ramp rate [kW/s]
    q_bat: float = 6.0         # battery capacity [Ah]
    soc0: float = 0.65         # initial SOC
    soc_min: float = 0.30
    soc_max: float = 0.90
    pbat_min: float = -70.0    # max charging power [kW] (negative = charging)
    pbat_max: float = 100.0    # max discharging power [kW]
    # ---- Section 3.2 of the paper (GIVEN) ----
    lam_soc: float = 10.0      # Eq. 12 running SOC weight
    lam_term: float = 100.0    # Eq. 13
    lam_low: float = 100.0     # Eq. 13
    soc_ref: float = 0.65
    soc_term_min: float = 0.65
    eta_bat_chg: float = 0.95  # Eq. 24 battery efficiencies (given in Sec. 4.2)
    eta_bat_dis: float = 0.98
    # ---- ASSUMED (not stated in the paper) ----
    g: float = 9.81
    rho_air: float = 1.2       # air density [kg/m^3]
    delta: float = 1.05        # rotating-mass factor
    # ---- CALIBRATED on the P_dem trace of the paper's Fig. 9a (calibrate_demand.py) ----
    eta_m: float = 0.725       # effective wheel -> DC-bus efficiency in traction (Eq. 2, P_wh >= 0)
    eta_regen: Optional[float] = 0.42    # effective recovered fraction of braking wheel power (Eq. 2, P_wh < 0);
    #                            None = use eta_m in both branches, exactly as Eq. 2 is printed
    accel_mode: str = "central"  # "central": a_t = (v_t+1 - v_t-1)/(2 dt), speed v_t (matches Fig. 9a)
    #                              "interval": a_t = (v_t+1 - v_t)/dt, mean speed of the interval
    eta_dc: float = 0.95       # DC/DC converter efficiency
    lhv: float = 120.0         # H2 lower heating value [MJ/kg] = [kJ/g]
    eta_fc_ref: float = 0.50   # reference FC efficiency in Eq. 24
    pfc_min: float = 0.0       # min fuel cell power [kW]
    pfc_prev0: float = 0.0     # fuel cell power before the first step [kW]
    fc_zero_mode: str = "off"  # "off": mdot(0)=0 (stack shut down at 0 kW)
    #                            "idle": mdot(0)=idle consumption (stack kept on)
    clip_regen: bool = True    # friction brakes absorb regen power below pbat_min


# --------------------------------------------------------------------------
# Fuel cell
# --------------------------------------------------------------------------
def _fit_fc_poly(lhv=120.0, deg=4):
    """Least-squares quartic for mdot(P) [g/s] through the digitised efficiency
    knots (relative-error weighting).  Returns coefficients, highest power first."""
    m = FC_EFF_KNOTS_P / (FC_EFF_KNOTS_ETA * lhv)
    return np.polyfit(FC_EFF_KNOTS_P, m, deg, w=1.0 / m)


_FC_POLY = _fit_fc_poly()


def fc_mdot(p_fc, par: Params = None):
    """Hydrogen mass flow [g/s] for net fuel cell power p_fc [kW] (Eq. 5).

    mdot(P) is a smooth, convex quartic fitted so that eta = P/(mdot*LHV)
    reproduces the digitised efficiency curve of Fig. 3.  The fitted intercept
    (about 0.012 g/s) is the idle hydrogen flow of a running stack.  With
    fc_zero_mode == "off" (default) the stack is considered shut down at exactly
    0 kW, so mdot(0) = 0."""
    par = par or Params()
    p = np.asarray(p_fc, dtype=float)
    m = np.polyval(_FC_POLY, p) * (120.0 / par.lhv)
    if par.fc_zero_mode == "off":
        m = np.where(p <= 1e-9, 0.0, m)
    return m


def fc_eff(p_fc, par: Params = None):
    """Fuel cell efficiency (Eq. 4).  Defined as 0 at P_fc = 0."""
    par = par or Params()
    p = np.asarray(p_fc, dtype=float)
    m = np.polyval(_FC_POLY, p) * (120.0 / par.lhv)
    return np.where(p <= 1e-9, 0.0, p / (m * par.lhv))


# --------------------------------------------------------------------------
# Battery (internal-resistance model, Eqs. 8-9)
# --------------------------------------------------------------------------
def bat_voc(soc):
    return np.interp(soc, BAT_SOC_KNOTS, BAT_VOC_KNOTS)


def bat_r(soc, p_bat):
    """Internal resistance [ohm]; discharge curve for p_bat >= 0, else charge."""
    return np.where(np.asarray(p_bat) >= 0,
                    np.interp(soc, BAT_SOC_KNOTS, BAT_RDIS_KNOTS),
                    np.interp(soc, BAT_SOC_KNOTS, BAT_RCHG_KNOTS))


def bat_current(soc, p_bat_kw):
    """Battery current [A] from terminal power [kW] (Eq. 8).
    Returns (current, feasible); infeasible when the discriminant is negative."""
    voc = bat_voc(soc)
    r = bat_r(soc, p_bat_kw)
    disc = voc ** 2 - 4.0 * r * np.asarray(p_bat_kw) * 1000.0
    ok = disc >= 0.0
    i = (voc - np.sqrt(np.where(ok, disc, 0.0))) / (2.0 * r)
    return i, ok


def soc_next(soc, p_bat_kw, par: Params):
    """SOC update (Eq. 9).  Returns (soc_next, feasible)."""
    i, ok = bat_current(soc, p_bat_kw)
    return soc - i * par.dt / (3600.0 * par.q_bat), ok


def voc_integral(soc_a, soc_b, n=2001):
    """Integral of Voc(SOC) dSOC from soc_a to soc_b [V]."""
    s = np.linspace(soc_a, soc_b, n)
    v = bat_voc(s)
    return float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(s)))


# --------------------------------------------------------------------------
# Driving cycle and power demand (Eqs. 1-2)
# --------------------------------------------------------------------------
def load_cycle(name_or_path):
    """Load an EPA 'col' file (2 header lines, then 'time_s<TAB>speed_mph').
    Returns (t [s], v [m/s])."""
    path = name_or_path
    if name_or_path in CYCLE_FILES:
        path = os.path.join(DATA_DIR, CYCLE_FILES[name_or_path])
    t, v = [], []
    with open(path) as fh:
        for line in fh.readlines()[2:]:
            parts = line.split()
            if len(parts) >= 2:
                t.append(float(parts[0]))
                v.append(float(parts[1]))
    return np.array(t), np.array(v) * MPH_TO_MS


def power_demand(v, par: Params):
    """DC-bus power demand [kW] for each of the N = len(v)-1 time steps.

    accel_mode "central" (default): step t uses the sampled speed v_t and the
    central-difference acceleration a_t = (v_t+1 - v_t-1)/(2 dt) (one-sided at
    the two ends) - this is what reproduces the P_dem trace of the paper's
    Fig. 9a.  accel_mode "interval": a_t = (v_t+1 - v_t)/dt with the mean speed
    of the interval.
    Eq. 2: traction P_dem = P_wh/eta_m, braking P_dem = P_wh*eta_regen
    (eta_regen = None means eta_m, as printed in the paper).
    Returns dict with p_wh, p_dem (after optional regen clipping), p_dem_raw."""
    v = np.asarray(v, dtype=float)
    if par.accel_mode == "central":
        a = (np.gradient(v) / par.dt)[:-1]
        vm = v[:-1]
    elif par.accel_mode == "interval":
        a = np.diff(v) / par.dt
        vm = 0.5 * (v[1:] + v[:-1])
    else:
        raise ValueError("unknown accel_mode %r" % par.accel_mode)
    moving = vm > 1e-9
    f_t = (par.f_roll * par.m * par.g * moving
           + 0.5 * par.rho_air * par.area * par.cd * vm ** 2
           + par.delta * par.m * a)
    p_wh = f_t * vm / 1000.0                                   # Eq. 1 [kW]
    k_regen = par.eta_m if par.eta_regen is None else par.eta_regen
    p_raw = np.where(p_wh >= 0, p_wh / par.eta_m, p_wh * k_regen)    # Eq. 2
    p_dem = p_raw.copy()
    if par.clip_regen:
        # The battery cannot absorb more than |pbat_min|; the paper declares such
        # cases "outside the scope".  We let the friction brakes take the excess.
        p_dem = np.maximum(p_dem, par.pbat_min)
    return {"p_wh": p_wh, "p_dem": p_dem, "p_dem_raw": p_raw, "a": a, "v_mid": vm}


# --------------------------------------------------------------------------
# Costs and performance metrics
# --------------------------------------------------------------------------
def stage_cost(soc, p_fc, par: Params):
    """Eq. 12: L = [mdot_H2 + lam_soc*max(0, SOC_ref - SOC)] * dt   [g]."""
    return (fc_mdot(p_fc, par) + par.lam_soc * np.maximum(0.0, par.soc_ref - soc)) * par.dt


def terminal_cost(soc, par: Params):
    """Eq. 13."""
    return (par.lam_term * (soc - par.soc_ref) ** 2
            + par.lam_low * np.maximum(0.0, par.soc_term_min - soc) ** 2)


def soc_correction(soc_f, par: Params):
    """SOC correction of Eq. 24 [g of H2].  Positive when the battery ended
    below SOC_ref (energy debt that the fuel cell has to pay back through the
    DC/DC and the battery charging loss), negative when it ended above
    (stored energy that will later replace fuel-cell energy, after the battery
    discharging loss).
    Eq. 24 is printed with eta_bat in the denominator and does not say what to do
    above SOC_ref; multiplying by the discharge efficiency there is our assumption."""
    e_kj = 3600.0 * par.q_bat * voc_integral(soc_f, par.soc_ref) / 1000.0   # [kJ]
    base = e_kj / (par.eta_fc_ref * par.eta_dc * par.lhv)
    if soc_f < par.soc_ref:
        return base / par.eta_bat_chg
    return base * par.eta_bat_dis


def simulate(p_fc, p_dem, par: Params, soc0=None):
    """Open-loop forward simulation of a given fuel-cell power sequence.
    Returns SOC trajectory (N+1), battery power (N) and a flag that is True when
    the battery can deliver the power (Eq. 8 discriminant >= 0) at every step.  The
    flag does NOT check the ramp, power or SOC limits; see metrics()."""
    n = len(p_dem)
    soc = np.empty(n + 1)
    soc[0] = par.soc0 if soc0 is None else soc0
    p_bat = p_dem - par.eta_dc * np.asarray(p_fc)          # Eq. 3
    ok_all = True
    for t in range(n):
        s, ok = soc_next(soc[t], p_bat[t], par)
        if p_bat[t] < 0:                       # full battery: surplus dissipated
            s = min(float(s), par.soc_max)
        soc[t + 1] = float(s)
        ok_all &= bool(ok)
    return soc, p_bat, ok_all


def metrics(p_fc, p_dem, v, par: Params, soc=None, p_bat=None):
    """All numbers reported in the paper's Tables 2-3 for one trajectory."""
    p_fc = np.asarray(p_fc, dtype=float)
    if soc is None:
        soc, p_bat, _ = simulate(p_fc, p_dem, par)
    n = len(p_fc)
    h2 = float(np.sum(fc_mdot(p_fc, par)) * par.dt)
    corr = soc_correction(float(soc[-1]), par)
    dp_ = np.diff(np.r_[par.pfc_prev0, p_fc])
    eta = fc_eff(p_fc, par)
    on = p_fc > 1e-9
    dist_km = float(np.sum(0.5 * (v[1:] + v[:-1])) * par.dt / 1000.0)
    j_cost = float(np.sum(stage_cost(soc[:-1], p_fc, par)) + terminal_cost(soc[-1], par))
    out = {
        "final_soc": float(soc[-1]),
        "soc_min": float(soc.min()), "soc_max": float(soc.max()),
        "h2_actual_g": h2,
        "soc_correction_g": float(corr),
        "h2_equiv_g": h2 + float(corr),
        "dp_objective_J": j_cost,
        "mspv_kw2": float(np.mean(dp_ ** 2)),
        "max_ramp_kw_per_s": float(np.abs(dp_).max() / par.dt),
        "pbat_min_kw": float(p_bat.min()), "pbat_max_kw": float(p_bat.max()),
        "pfc_min_kw": float(p_fc.min()), "pfc_max_kw": float(p_fc.max()),
        "pfc_mean_kw": float(p_fc.mean()),
        "fc_on_share_pct": float(100.0 * on.mean()),
        "distance_km": dist_km,
        "n_steps": int(n),
    }
    # Efficiency shares over ALL time steps; a point with P_fc = 0 has eta := 0
    # and therefore fails every threshold.  "_on" variants use FC-on points only.
    for th in (0.5, 0.3, 0.1):
        key = "eta_ge_%02d" % int(th * 100)
        out[key + "_pct"] = float(100.0 * np.mean(eta >= th))
        out[key + "_on_pct"] = float(100.0 * np.mean(eta[on] >= th)) if on.any() else 0.0
    out["mean_fc_eff_energy_weighted"] = (
        float(p_fc.sum() * par.dt / (h2 * par.lhv)) if h2 > 0 else 0.0)
    out["h2_equiv_g_per_100km"] = out["h2_equiv_g"] / dist_km * 100.0
    return out


def energy_balance(p_fc, p_dem, soc, p_bat, par: Params):
    """Energy-balance sanity numbers [kJ]: bus balance residual and battery
    book-keeping (terminal energy = chemical energy change - ohmic loss)."""
    p_fc = np.asarray(p_fc, dtype=float)
    bus_resid = float(np.abs(p_dem - par.eta_dc * p_fc - p_bat).max())
    i, _ = bat_current(soc[:-1], p_bat)
    r = bat_r(soc[:-1], p_bat)
    voc = bat_voc(soc[:-1])
    e_term = float(np.sum(p_bat) * par.dt)                      # kJ out of terminals
    e_chem = float(np.sum(voc * i) * par.dt / 1000.0)           # kJ drawn from cells
    e_loss = float(np.sum(r * i ** 2) * par.dt / 1000.0)        # kJ ohmic loss
    e_voc_int = 3600.0 * par.q_bat * voc_integral(float(soc[-1]), float(soc[0])) / 1000.0
    return {
        "bus_balance_max_residual_kw": bus_resid,
        "e_demand_kj": float(np.sum(p_dem) * par.dt),
        "e_fc_bus_kj": float(par.eta_dc * np.sum(p_fc) * par.dt),
        "e_bat_terminal_kj": e_term,
        "e_bat_chemical_kj": e_chem,
        "e_bat_ohmic_loss_kj": e_loss,
        "battery_residual_kj": e_chem - e_loss - e_term,
        "e_chem_from_voc_integral_kj": e_voc_int,
        "voc_integral_vs_stepwise_kj": e_voc_int - e_chem,
    }


if __name__ == "__main__":
    par = Params()
    print("FC quartic coeffs (c0..c4):", _FC_POLY[::-1])
    e = fc_eff(FC_EFF_KNOTS_P, par)
    print("max |eta_fit - eta_digitised| = %.4f" % np.abs(e - FC_EFF_KNOTS_ETA).max())
    print("max rel. diff vs digitised H2-rate curve = %.3f" %
          np.abs(fc_mdot(FC_H2_CHECK_P, par) / FC_H2_CHECK_MDOT - 1).max())
    pp = np.linspace(0.01, 60, 6000)
    print("peak eta %.4f at %.2f kW; eta(60)=%.4f; mdot(60)=%.4f g/s" %
          (fc_eff(pp, par).max(), pp[fc_eff(pp, par).argmax()], fc_eff(60, par), fc_mdot(60, par)))
    for c in CYCLE_FILES:
        t, v = load_cycle(c)
        d = power_demand(v, par)
        print(c, "N=%d dist=%.2f km Pdem max %.1f min %.1f (raw min %.1f) mean %.2f kW, clipped steps %d" % (
            len(t) - 1, np.sum(d["v_mid"]) / 1000, d["p_dem"].max(), d["p_dem"].min(),
            d["p_dem_raw"].min(), d["p_dem"].mean(), int((d["p_dem_raw"] < par.pbat_min).sum())))

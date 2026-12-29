"""
calibrate_demand.py
===================
Where do eta_m = 0.725, eta_regen = 0.42 and the central-difference
acceleration in fchev_model.py come from?

The paper does not tabulate its traction-motor map (Fig. 2 is a 3-D picture),
so the wheel-power -> DC-bus-demand conversion of Eq. 2 cannot be rebuilt from
the text.  But Fig. 9a of the paper plots the resulting demand P_dem(t) on US06
(blue dotted curve).  This script

  1. extracts the raster of Fig. 9 from the PDF (2121 x 2305 px) and reads the
     blue dotted curve off panel (a) (colour mask; axes calibrated on the tick
     marks: 0 s -> x = 174.5 px, 600 s -> 1943.5 px, 0 kW -> y = 418.5 px,
     50 kW = 123 px);
  2. fits   P_dem = P_wh/eta_m  (P_wh >= 0),  P_dem = k_regen*P_wh  (P_wh < 0)
     to those points by least squares, with P_wh from Eq. 1 and the EPA US06
     speed trace, for two ways of differentiating the speed (central
     difference / interval difference) and a free time shift (the paper's
     trace is 596 s long, i.e. it starts about 3 s into the 600 s EPA file);
  3. writes the digitised points to code/paper_fig9a_pdem_digitised.csv.

What is and is not identified
-----------------------------
Only the DEMAND TRACE is fitted - no hydrogen figure of the paper is used.
The fit identifies the two lumped factors of Eq. 2 given the textbook values
delta = 1.05 and rho_air = 1.2 kg/m^3; the fitted factors depend on
these assumed values.
The values are "effective" factors: 0.725 is below the range of the motor map
in Fig. 2 (0.78-0.98), and 0.42 is far below it, which may point to
further losses, a regenerative-braking limit or other model differences that the
text does not describe.

Usage:  python3 calibrate_demand.py      (re-digitises and prints the fits)
"""
import os
import numpy as np
from scipy.optimize import least_squares

import fchev_model as fm

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(HERE, "..", "energies-19-06101.pdf")
CSV = os.path.join(HERE, "paper_fig9a_pdem_digitised.csv")

# axis calibration of Fig. 9a inside the embedded raster (pixels)
X0, X600 = 174.5, 1943.5
Y0, PX_PER_KW = 418.5, 123.0 / 50.0


def digitise():
    """Returns (t [s on the paper's axis], P_dem [kW]) - one point per pixel
    column that contains blue-curve pixels."""
    import pymupdf
    doc = pymupdf.open(PDF)
    page = doc[10]                                   # page 11: Fig. 9
    pix = None
    for im in page.get_images(full=True):
        p = pymupdf.Pixmap(doc, im[0])
        if (p.width, p.height) == (2121, 2305):
            pix = p if p.n <= 3 else pymupdf.Pixmap(pymupdf.csRGB, p)
    if pix is None:
        raise RuntimeError("Fig. 9 raster not found in the PDF")
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    blue = (b > 150) & (r < 90) & (g < 160) & (b - r > 90)
    blue[588:, :] = False                            # below panel (a)
    blue[:60, :] = False
    blue[60:190, 200:980] = False                    # legend box
    blue[:, :182] = False                            # left of the frame
    blue[:, 1938:] = False                           # right of the frame
    ys, xs = np.where(blue)
    cols = np.unique(xs)
    t = (cols - X0) / ((X600 - X0) / 600.0)
    p = np.array([(Y0 - ys[xs == c].mean()) / PX_PER_KW for c in cols])
    return t, p


def digitise_pfc():
    """Red solid curve of Fig. 9a = fuel cell power of the paper's IQL policy
    (representative run).  Returns P_fc [kW] at t = 0.5, 1.5, ..., 595.5 s."""
    import pymupdf
    doc = pymupdf.open(PDF)
    pix = None
    for im in doc[10].get_images(full=True):
        p = pymupdf.Pixmap(doc, im[0])
        if (p.width, p.height) == (2121, 2305):
            pix = p if p.n <= 3 else pymupdf.Pixmap(pymupdf.csRGB, p)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    red = (r > 180) & (g < 110) & (b < 110)
    red[588:, :] = False
    red[:60, :] = False
    red[60:190, 200:980] = False
    red[:, :182] = False
    red[:, 1938:] = False
    ys, xs = np.where(red)
    cols = np.unique(xs)
    t = (cols - X0) / ((X600 - X0) / 600.0)
    p = np.array([(Y0 - ys[xs == c].mean()) / PX_PER_KW for c in cols])
    return np.maximum(np.interp(np.arange(0.5, 596.0, 1.0), t, p), 0.0)


def fc_curve_check():
    """Independent check of the digitised fuel-cell curve: integrate OUR
    mdot(P) over the paper's IQL fuel-cell-power trace (Fig. 9a) and compare
    with the hydrogen mass the paper reports for IQL in Table 2 (215.272 g)."""
    pfc = digitise_pfc()
    h2 = float(np.sum(fm.fc_mdot(pfc, fm.Params())))
    return {"iql_pfc_mean_kw": float(pfc.mean()), "iql_h2_with_our_curve_g": h2,
            "paper_iql_actual_h2_g": 215.272, "ratio": h2 / 215.272}


def load_points(redo=False):
    if redo or not os.path.exists(CSV):
        t, p = digitise()
        np.savetxt(CSV, np.c_[t, p], fmt="%.3f", delimiter=",",
                   header="t_s_paper_axis,p_dem_kw  (digitised from the blue dotted curve of Fig. 9a, Energies 2026, 19, 6101)")
    d = np.loadtxt(CSV, delimiter=",")
    return d[:, 0], d[:, 1]


def wheel_power(v, par, accel_mode):
    """Eq. 1 on the 601 EPA samples; returns (sample times, P_wh [kW])."""
    if accel_mode == "central":
        a, vv, tt = np.gradient(v) / par.dt, v, np.arange(len(v), dtype=float)
    else:
        a, vv, tt = np.diff(v) / par.dt, 0.5 * (v[1:] + v[:-1]), np.arange(len(v) - 1) + 0.5
    f = par.f_roll * par.m * par.g * (vv > 1e-9) + 0.5 * par.rho_air * par.area * par.cd * vv ** 2 + par.delta * par.m * a
    return tt, f * vv / 1000.0


def model_at(tc, x, tt, pw):
    eta, k, lag = x
    return np.interp(tc + lag, tt, np.where(pw >= 0, pw / eta, pw * k))


def fit(tc, pc, accel_mode="central", free=("eta", "k", "lag"), x0=(0.8, 0.5, 3.0)):
    """Least-squares fit.  Returns dict(eta_m, eta_regen, lag_s, rms_kw, ...)."""
    par = fm.Params()
    _, v = fm.load_cycle("US06")
    tt, pw = wheel_power(v, par, accel_mode)
    names = ("eta", "k", "lag")
    m = np.array([n in free for n in names])
    x0 = np.array(x0, float)
    lo, hi = np.array([0.4, 0.0, 0.0]), np.array([1.0, 1.0, 6.0])

    def full(z):
        x = x0.copy()
        x[m] = z
        return x

    r = least_squares(lambda z: model_at(tc, full(z), tt, pw) - pc, x0[m], bounds=(lo[m], hi[m]))
    x = full(r.x)
    e = model_at(tc, x, tt, pw) - pc
    pd = np.where(pw >= 0, pw / x[0], pw * x[1])
    cov = np.linalg.inv(r.jac.T @ r.jac) * float(np.mean(e ** 2))
    sd = np.zeros(3)
    sd[m] = np.sqrt(np.diag(cov))
    return {"accel_mode": accel_mode, "eta_m": float(x[0]), "eta_regen": float(x[1]), "lag_s": float(x[2]),
            "eta_m_sd": float(sd[0]), "eta_regen_sd": float(sd[1]),
            "rms_kw": float(np.sqrt(np.mean(e ** 2))), "median_abs_kw": float(np.median(np.abs(e))),
            "n_points": int(len(tc)), "model_mean_kw": float(pd[:600].mean()),
            "model_max_kw": float(pd.max()), "model_min_kw": float(pd.min())}


def summary(redo=False):
    """Everything run_all.py reports about the calibration."""
    tc, pc = load_points(redo)
    par = fm.Params()
    out = {"n_points": int(len(tc)), "paper_trace_max_kw": float(pc.max()), "paper_trace_min_kw": float(pc.min()),
           "fit_central": fit(tc, pc, "central"),
           "fit_interval": fit(tc, pc, "interval"),
           # Eq. 2 exactly as printed (one eta_m for both directions)
           "fit_central_single_eta": None, "textbook_092": None,
           "adopted": {"eta_m": par.eta_m, "eta_regen": par.eta_regen, "accel_mode": par.accel_mode}}
    # single-efficiency variant: k = eta  ->  fit eta only by a 1-D scan
    _, v = fm.load_cycle("US06")
    tt, pw = wheel_power(v, par, "central")
    lag = out["fit_central"]["lag_s"]
    best = None
    for eta in np.arange(0.50, 1.0001, 0.005):
        e = model_at(tc, (eta, eta, lag), tt, pw) - pc
        rms = float(np.sqrt(np.mean(e ** 2)))
        if best is None or rms < best[1]:
            best = (float(eta), rms)
    out["fit_central_single_eta"] = {"eta_m": best[0], "rms_kw": best[1]}
    tti, pwi = wheel_power(v, par, "interval")
    e = model_at(tc, (0.92, 0.92, out["fit_interval"]["lag_s"]), tti, pwi) - pc
    out["textbook_092"] = {"eta_m": 0.92, "eta_regen": 0.92, "accel_mode": "interval",
                           "rms_kw": float(np.sqrt(np.mean(e ** 2)))}
    # residual of the ADOPTED (rounded) parameters
    e = model_at(tc, (par.eta_m, par.eta_regen, lag), tt, pw) - pc
    out["adopted"]["rms_kw"] = float(np.sqrt(np.mean(e ** 2)))
    out["adopted"]["lag_s"] = lag
    out["adopted"]["model_mean_kw"] = float(np.where(pw >= 0, pw / par.eta_m, pw * par.eta_regen)[:600].mean())
    try:
        out["fc_curve_check"] = fc_curve_check()
    except Exception as exc:                          # PDF not available: skip
        out["fc_curve_check"] = None
        print("fc_curve_check skipped:", exc)
    return out


if __name__ == "__main__":
    s = summary(redo=True)
    print("digitised points: %d, trace max %.1f kW, min %.1f kW" % (s["n_points"], s["paper_trace_max_kw"], s["paper_trace_min_kw"]))
    for key in ("fit_central", "fit_interval"):
        f = s[key]
        print("%-13s eta_m %.3f (+-%.3f)  eta_regen %.3f (+-%.3f)  shift %.2f s  rms %.2f kW  | model mean %.2f max %.1f min %.1f kW" % (
            key, f["eta_m"], f["eta_m_sd"], f["eta_regen"], f["eta_regen_sd"], f["lag_s"], f["rms_kw"],
            f["model_mean_kw"], f["model_max_kw"], f["model_min_kw"]))
    print("single eta for both directions (Eq. 2 as printed): eta %.3f, rms %.2f kW" % (
        s["fit_central_single_eta"]["eta_m"], s["fit_central_single_eta"]["rms_kw"]))
    print("textbook guess eta 0.92 both ways, interval difference: rms %.2f kW" % s["textbook_092"]["rms_kw"])
    if s["fc_curve_check"]:
        c = s["fc_curve_check"]
        print("FC-curve check: paper IQL P_fc trace (mean %.2f kW) x our mdot curve = %.1f g; paper Table 2 IQL actual H2 = %.1f g (ratio %.3f)" % (
            c["iql_pfc_mean_kw"], c["iql_h2_with_our_curve_g"], c["paper_iql_actual_h2_g"], c["ratio"]))
    print("adopted: eta_m %.3f, eta_regen %.2f, %s difference -> rms %.2f kW" % (
        s["adopted"]["eta_m"], s["adopted"]["eta_regen"], s["adopted"]["accel_mode"], s["adopted"]["rms_kw"]))

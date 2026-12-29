"""
digitise_cycles.py
==================
Recover the paper's driving cycles from the raster images embedded in the PDF.

The paper trains on ARTEMIS Urban, FTP-75, CCBC and HWFET (Fig. 6) and tests on
US06 (Fig. 8a) and a GPS-recorded trip (Fig. 8b).  FTP-75, HWFET and US06 are
public EPA files.  The other three are read off the figures here:
    data/artemis_urban_digitised.csv, data/ccbc_digitised.csv  (Fig. 6)
    data/cycle2_digitised.csv                                  (Fig. 8b)
The GPS log itself is only available from the authors on request.

Method: the curve is a stroked line of constant width.  Eroding the coloured mask
with a disc slightly thinner than the stroke leaves the centre line.  Each second
takes the middle of the eroded column, or its top / bottom at a local peak / valley.
The same procedure is run on FTP-75, HWFET and US06, where the truth is known, to
measure the error (data/digitisation_check.json).
"""
import json
import os
import numpy as np
from scipy import ndimage as ndi
import pymupdf
from fchev_model import Params, load_cycle, power_demand, DATA_DIR

PDF = os.path.join(DATA_DIR, "..", "energies-19-06101.pdf")


def pdf_image(doc, xref):
    p = pymupdf.Pixmap(doc, xref)
    if p.alpha:
        p = pymupdf.Pixmap(p, 0)
    if p.n != 3:
        p = pymupdf.Pixmap(pymupdf.csRGB, p)
    return np.frombuffer(p.samples, np.uint8).reshape(p.height, p.width, 3).astype(int)


def erode(mask, r):
    yy, xx = np.mgrid[-int(r + 1):int(r + 1) + 1, -int(r + 1):int(r + 1) + 1]
    return ndi.binary_erosion(mask, structure=(xx ** 2 + yy ** 2) <= r * r)


def stroke_radius(mask):
    """Half the vertical thickness of the flat parts (mode of the column runs)."""
    lab = mask.sum(0)
    lab = lab[lab > 0]
    vals, cnt = np.unique(lab, return_counts=True)
    return vals[np.argmax(cnt)] / 2.0


def trace(mask, r, x0, px_per_s, y0, px_per_ms, n, axis_row):
    """Speed [m/s] at t = 0..n-1 s.  y0 = pixel row of zero speed, axis_row = first
    row hidden by the horizontal axis.  A curve that reaches the axis is continued
    straight down before the erosion; a column without any colour is standstill
    (the zero line lies behind the axis)."""
    m = mask[:axis_row + 40].copy()
    m[axis_row - 1:] = m[axis_row - 3:axis_row - 1].any(0)[None, :]
    er = erode(m, r)[:int(round(y0)) + 1]
    w = m.shape[1]
    lo, hi = np.full(w, np.nan), np.full(w, np.nan)      # speeds
    empty = ~mask[:axis_row].any(0)
    hi[empty] = lo[empty] = 0.0
    for x in np.where(er.any(0))[0]:
        ys = np.where(er[:, x])[0]
        hi[x] = (y0 - ys[0]) / px_per_ms
        lo[x] = max(0.0, (y0 - ys[-1]) / px_per_ms)
    good = ~np.isnan(hi)
    xs = np.arange(w)
    hi = np.interp(xs, xs[good], hi[good])
    lo = np.interp(xs, xs[good], lo[good])
    mid = 0.5 * (hi + lo)
    out = mid.copy()
    k = 2
    for x in range(k, w - k):
        if hi[x] >= hi[x - k:x + k + 1].max() - 1e-9 and mid[x] >= max(mid[x - k], mid[x + k]):
            out[x] = hi[x]
        elif lo[x] <= lo[x - k:x + k + 1].min() + 1e-9 and mid[x] <= min(mid[x - k], mid[x + k]):
            out[x] = lo[x]
    return np.maximum(0.0, np.interp(x0 + px_per_s * np.arange(n), xs, out))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ---- Axis calibration read from the tick marks (pixel centres) -------------------
FIG6 = dict(xref=3761, x0=955.3, px_per_s=1.7532, y0=3449.2, px_per_ms=106.5, axis_row=3442, r=7.0)
FIG8A = dict(xref=3883, x0=352.0, px_per_s=3.756, y0=972.0, px_per_ms=21.45, axis_row=968, r=6.0)
FIG8B = dict(xref=3885, x0=352.0, px_per_s=0.518, y0=972.0, px_per_ms=21.45, axis_row=968, r=6.0)
# Sections of Fig. 6 [s] (where the line changes colour) and pixel ranges of each colour
SECTIONS = {"ARTEMIS Urban": (0, 968, 964, 2655), "FTP-75": (968, 2826, 2653, 5914),
            "CCBC": (2826, 4104, 5907, 8151), "HWFET": (4104, 4869, 8148, 9495)}


def _colour_mask(im, ref, tol=150):
    return np.abs(im - np.asarray(ref)).sum(2) < tol


def _fig6_section(im, name):
    ta, tb, xa, xb = SECTIONS[name]
    block = im[1000:3400, xa + 5:xb - 5].reshape(-1, 3)
    sat = block.max(1) - block.min(1)
    ref = np.median(block[sat > 100], axis=0)            # the section's own line colour
    m = _colour_mask(im, ref)
    m[:700, :6300] = False                              # legend
    m[:, :xa] = False
    m[:, xb + 1:] = False
    c = FIG6
    return trace(m, c["r"], c["x0"] + c["px_per_s"] * ta, c["px_per_s"], c["y0"],
                 c["px_per_ms"], tb - ta, c["axis_row"])


def _fig8(im, c, ref, legend_x, n):
    m = _colour_mask(im, ref, 90 if c is FIG8A else 150)
    m[:240, :legend_x] = False
    return trace(m, c["r"], c["x0"], c["px_per_s"], c["y0"], c["px_per_ms"], n, c["axis_row"])


def _align(v, true):
    best = (np.inf, 0)
    for s in range(-60, 61):
        a = np.arange(len(v)) + s
        ok = (a >= 0) & (a < len(true))
        if ok.sum() >= 0.9 * len(v):
            best = min(best, (rmse(v[ok], true[a[ok]]), s))
    return best


KERNELS = {"none": [1.0], "3-tap": [.25, .5, .25], "5-tap": [1/9, 2/9, 3/9, 2/9, 1/9],
           "7-tap": [1/16, 2/16, 3/16, 4/16, 3/16, 2/16, 1/16]}


def smooth(v, name):
    k = np.array(KERNELS[name])
    h = len(k) // 2
    return np.convolve(np.pad(v, h, "edge"), k, "valid")


def demand_error(v, ref):
    """Error of the power demand [kW] caused by the digitised speed, per kernel."""
    par = Params()
    p0 = power_demand(ref, par)["p_dem"]
    out = {}
    for k in KERNELS:
        p = power_demand(smooth(v, k), par)["p_dem"]
        out[k] = {"rmse_kw": rmse(p, p0), "max_kw": float(p.max()), "max_true_kw": float(p0.max()),
                  "mean_kw": float(p.mean()), "mean_true_kw": float(p0.mean()),
                  "share_above_50kw_pct": float(100 * (p > 50).mean()),
                  "share_above_50kw_true_pct": float(100 * (p0 > 50).mean())}
    return out


def redraw_as_fig8b(v):
    """Draw a known cycle with the scale and stroke of Fig. 8b, then digitise it."""
    from PIL import Image, ImageDraw
    c, up = FIG8B, 4
    w = int(c["x0"] + c["px_per_s"] * len(v)) + 60
    im = Image.new("L", (w * up, 1100 * up), 0)
    dr = ImageDraw.Draw(im)
    pts = [((c["x0"] + c["px_per_s"] * i) * up, (c["y0"] - c["px_per_ms"] * u) * up) for i, u in enumerate(v)]
    rad = 6.5 * up
    dr.line(pts, fill=255, width=int(2 * rad))
    for x, y in pts:
        dr.ellipse((x - rad, y - rad, x + rad, y + rad), fill=255)
    a = np.asarray(im.resize((w, 1100), Image.BOX)) > 127
    a = a.copy()
    a[c["axis_row"]:] = False
    return trace(a, c["r"], c["x0"], c["px_per_s"], c["y0"], c["px_per_ms"], len(v), c["axis_row"])


def main():
    doc = pymupdf.open(PDF)
    im6 = pdf_image(doc, FIG6["xref"])
    seg = {k: _fig6_section(im6, k) for k in SECTIONS}
    c1 = _fig8(pdf_image(doc, FIG8A["xref"]), FIG8A, (125, 78, 78), 1000, 597)
    c2 = _fig8(pdf_image(doc, FIG8B["xref"]), FIG8B, (0, 0, 255), 1100, 4343)
    check = {}
    for name, v, ref in (("FTP-75 (Fig. 6)", seg["FTP-75"], load_cycle(os.path.join(DATA_DIR, "ftpcol.txt"))[1]),
                         ("HWFET (Fig. 6)", seg["HWFET"], load_cycle("HWFET")[1]),
                         ("US06 (Fig. 8a)", c1, load_cycle("US06")[1])):
        e, s = _align(v, ref)
        a = np.arange(len(v)) + s
        ok = (a >= 0) & (a < len(ref))
        check[name] = {"rmse_ms": e, "shift_s": int(s), "distance_digitised_km": float(v[ok].sum() / 1000),
                       "distance_official_km": float(ref[a[ok]].sum() / 1000),
                       "demand": demand_error(v[ok], ref[a[ok]])}
    test = np.r_[load_cycle("US06")[1], load_cycle(os.path.join(DATA_DIR, "ftpcol.txt"))[1], load_cycle("HWFET")[1]]
    red = redraw_as_fig8b(test)
    check["Fig. 8b scale test (US06 + FTP-75 + HWFET redrawn)"] = {
        "rmse_ms": rmse(red, test), "demand": demand_error(red, test)}
    for name, v, ref, src in (("ARTEMIS Urban", seg["ARTEMIS Urban"], 4.874, "DieselNet (993 s version)"),
                              ("CCBC", seg["CCBC"], 5.897, "PMC8892655 (1314 s version)"),
                              ("Cycle II", c2, 57.0, "paper, Sec. 4.1")):
        check[name] = {"distance_digitised_km": float(v.sum() / 1000), "distance_published_km": ref, "source": src,
                       "seconds": len(v), "v_max_ms": float(v.max())}
    json.dump(check, open(os.path.join(DATA_DIR, "digitisation_check.json"), "w"), indent=1)
    print(json.dumps(check, indent=1))
    for fn, v in (("artemis_urban_digitised.csv", seg["ARTEMIS Urban"]), ("ccbc_digitised.csv", seg["CCBC"]),
                  ("cycle2_digitised.csv", c2)):
        np.savetxt(os.path.join(DATA_DIR, fn), np.c_[np.arange(len(v)), v], fmt=["%d", "%.4f"],
                   delimiter=",", header="time_s,speed_m_per_s  (digitised from Energies 2026, 19, 6101, CC BY 4.0)")


if __name__ == "__main__":
    main()

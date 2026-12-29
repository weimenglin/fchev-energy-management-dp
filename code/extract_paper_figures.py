#!/usr/bin/env python3
"""Extract figures, tables and key equations of energies-19-06101.pdf as tight 300-dpi PNG crops.

Usage:  python3 extract_paper_figures.py [pdf_path] [out_dir]

Method (no embedded-image extraction; every crop is a page render, so vector art is kept):
  * figures  : the band between the last body-text line above the caption and the caption
               itself, then trimmed to the ink bounding box (caption excluded).
  * tables   : from the "Table N." title line down to the next body-text line, trimmed.
  * equations: the band between the body-text lines around the "(N)" label, trimmed
               (equation number excluded).
Outputs fig01..fig15.png, table1..table8.png, eqNN.png and manifest.json in out_dir.
"""
import json
import os
import re
import sys

import numpy as np
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "energies-19-06101.pdf")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "paper_figures")
DPI = 300             # base resolution
MAX_DPI = 600         # figures/equations narrower than MIN_WIDTH_PX at 300 dpi are rendered finer
MIN_WIDTH_PX = 1600
GAP = 3.0             # glyph ink can overshoot a text-line bbox by ~2 pt; keep this clearance
PAD_PT = 2.0          # white margin kept around the trimmed ink box (points)
EQUATIONS = [11, 12, 13, 18, 19, 23, 24]
N_FIG, N_TAB = 15, 8
HEADER_Y = 60         # running header + rule live above this y
FOOTER_Y = 790        # doi footer lives below this y

# Per-item overrides of the automatic search band (points): {key: dict(x0=,y0=,x1=,y1=)}
OVERRIDES = {}


def page_lines(page):
    """All text lines of a page as dicts(bbox, text, size, font)."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            out.append(dict(bbox=pymupdf.Rect(l["bbox"]),
                            text="".join(s["text"] for s in l["spans"]).strip(),
                            size=max(s["size"] for s in spans),
                            font=spans[0]["font"]))
    out.sort(key=lambda d: (d["bbox"].y0, d["bbox"].x0))
    return out


def is_body(l):
    """Main-column running text (paragraph line or section heading)."""
    b = l["bbox"]
    return (l["font"].startswith("TeXGyrePagella") and l["size"] >= 9.7
            and (165 <= b.x0 <= 167.5 or 187 <= b.x0 <= 189.5) and b.width > 20
            and HEADER_Y < b.y0 < FOOTER_Y)


def caption_lines(lines, label):
    """Caption/title lines (9-pt, left margin of the main column) starting with `label`."""
    start = None
    for i, l in enumerate(lines):
        if l["text"].startswith(label) and l["size"] < 9.5 and 165 <= l["bbox"].x0 <= 167.5:
            start = i
            break
    if start is None:
        return None
    cap = [lines[start]]
    for l in lines[start + 1:]:
        prev = cap[-1]["bbox"]
        if (l["size"] < 9.5 and 165 <= l["bbox"].x0 <= 167.5
                and -1 <= l["bbox"].y0 - prev.y1 <= 4):
            cap.append(l)
        elif l["bbox"].y0 - prev.y1 > 4:
            break
    return cap


def join_caption(cap):
    txt = ""
    for l in cap:
        t = l["text"]
        txt = t if not txt else (txt + " " + t)
    return re.sub(r"\s+", " ", txt).strip()


def trim(page, rect, pad=PAD_PT, thr=245):
    """Shrink rect to the bounding box of non-white pixels (+pad)."""
    scale = 150 / 72
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=rect, alpha=False)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    ink = (a.min(axis=2) < thr)
    ys, xs = np.where(ink.any(axis=1))[0], np.where(ink.any(axis=0))[0]
    if len(ys) == 0:
        return rect
    x0 = rect.x0 + xs[0] / scale - pad
    x1 = rect.x0 + (xs[-1] + 1) / scale + pad
    y0 = rect.y0 + ys[0] / scale - pad
    y1 = rect.y0 + (ys[-1] + 1) / scale + pad
    return pymupdf.Rect(x0, y0, x1, y1) & page.rect


def render(page, rect, path, min_width=0):
    """Render at DPI; small items are rendered finer (up to MAX_DPI) to reach min_width px."""
    dpi = DPI
    if min_width and rect.width * DPI / 72 < min_width:
        dpi = min(MAX_DPI, int(np.ceil(min_width * 72 / rect.width)))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), clip=rect, alpha=False)
    pix.save(path)
    return pix.width, pix.height, dpi


def apply_override(key, rect):
    o = OVERRIDES.get(key, {})
    return pymupdf.Rect(o.get("x0", rect.x0), o.get("y0", rect.y0),
                        o.get("x1", rect.x1), o.get("y1", rect.y1))


def main():
    os.makedirs(OUT, exist_ok=True)
    doc = pymupdf.open(PDF)
    pl = [page_lines(p) for p in doc]
    manifest = []

    def add(fname, kind, number, pno, caption, page, band):
        band = apply_override(fname[:-4], band)
        rect = trim(page, band)
        w, h, dpi = render(page, rect, os.path.join(OUT, fname),
                           0 if kind == "table" else MIN_WIDTH_PX)
        manifest.append(dict(file=fname, kind=kind, number=number, page=pno + 1, caption=caption,
                             width_px=w, height_px=h, aspect=round(w / h, 4), dpi=dpi,
                             clip_pt=[round(v, 1) for v in rect]))
        print(f"{fname:12s} p{pno + 1:<2d} {w}x{h} @{dpi}  band y {band.y0:.0f}-{band.y1:.0f}  | {caption[:70]}")

    # ---- figures -------------------------------------------------------------
    for n in range(1, N_FIG + 1):
        for pno, lines in enumerate(pl):
            cap = caption_lines(lines, f"Figure {n}.")
            if cap:
                break
        else:
            print("!! caption not found: Figure", n)
            continue
        cy = cap[0]["bbox"].y0
        above = [l["bbox"].y1 for l in lines if l["bbox"].y1 <= cy and
                 (is_body(l) or (l["size"] < 9.5 and 165 <= l["bbox"].x0 <= 167.5
                                 and re.match(r"(Figure|Table) \d+\.|Note:", l["text"])))]
        # also stop at the last line of a preceding caption / table block
        prev_caps = [l["bbox"].y1 for l in lines if l["bbox"].y1 <= cy - 20 and l["size"] < 9.5
                     and l["font"].startswith("TeXGyrePagella") and 165 <= l["bbox"].x0 <= 167.5
                     and l["bbox"].width > 150]
        # a display equation directly above the figure: stop below its "(N)" label
        eqs = [l["bbox"].y1 + 4 for l in lines if l["bbox"].y1 <= cy and l["bbox"].x0 > 520
               and re.fullmatch(r"\(\d+\)", l["text"])]
        top = max(above + prev_caps + eqs + [HEADER_Y])
        band = pymupdf.Rect(30, top + GAP, 566, cy - 0.5)
        add(f"fig{n:02d}.png", "figure", n, pno, join_caption(cap), doc[pno], band)

    # ---- tables --------------------------------------------------------------
    for n in range(1, N_TAB + 1):
        for pno, lines in enumerate(pl):
            cap = caption_lines(lines, f"Table {n}.")
            if cap:
                break
        else:
            print("!! title not found: Table", n)
            continue
        ty = cap[0]["bbox"].y0
        below = [l["bbox"].y0 for l in lines if l["bbox"].y0 > cap[-1]["bbox"].y1 and is_body(l)]
        bottom = min(below + [FOOTER_Y])
        band = pymupdf.Rect(30, ty - 1.5, 566, bottom - GAP)
        add(f"table{n}.png", "table", n, pno, join_caption(cap), doc[pno], band)

    # ---- equations -----------------------------------------------------------
    for n in EQUATIONS:
        hit = None
        for pno, page in enumerate(doc):
            for r in page.search_for(f"({n})"):
                if r.x0 > 520:
                    hit = (pno, r)
                    break
            if hit:
                break
        if not hit:
            print("!! equation label not found:", n)
            continue
        pno, r = hit
        lines = pl[pno]
        yc = (r.y0 + r.y1) / 2
        up = [l["bbox"].y1 for l in lines if is_body(l) and l["bbox"].y1 <= yc - 3]
        dn = [l["bbox"].y0 for l in lines if is_body(l) and l["bbox"].y0 >= yc + 3]
        band = pymupdf.Rect(160, max(up + [HEADER_Y]) + GAP, r.x0 - 3, min(dn + [FOOTER_Y]) - GAP)
        add(f"eq{n}.png", "equation", n, pno, f"Equation ({n})", doc[pno], band)

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(source="energies-19-06101.pdf",
                       citation="Energies 2026, 19, 6101 (CC BY 4.0), https://doi.org/10.3390/en19246101",
                       base_dpi=DPI, items=manifest), f, ensure_ascii=False, indent=2)
    print("wrote", len(manifest), "items")


if __name__ == "__main__":
    main()

"""
Zero-dependency SVG generator for the flagship retrospective collapse-severity
attribution figure: MH_LAT_06 (Latur) & MH_BID_03 (Beed), 2015 vs 2013, d10..d30.

Data source: verbatim output of validated `omega_lab/03_casadi_gmam_instantons.py`
(z-scaled config: M=25, max_iter=500, sigma1=0.03426, sigma2=0.02284, CasADi 3.8.2).

SCOPE: Retrospective collapse-severity attribution ONLY — NOT an early-warning
system. V_j coincides with or lags the SMA collapse threshold signal (confirmed
by direct IPOPT bypass test).
"""
import html
import os

LATUR_ROWS = [
    (10, 4,  0.274, 0.259, -0.13,   4.6, 124.8,   0.000,   0.000,  43, "Solve_Succeeded"),
    (11, 4,  0.361, 0.259,  8.71,  11.2,  90.1,   2.157,   0.000, 184, "Solve_Succeeded"),
    (12, 4,  0.292, 0.258,  1.92,   4.0, 128.4,   0.000,   6.254,  26, "Solve_Succeeded"),
    (13, 5,  0.275, 0.257,  0.31,  22.7, 129.8,   4.935,   0.000, 134, "Solve_Succeeded"),
    (14, 5,  0.296, 0.254,  1.42,   1.0, 118.8,   0.000,   0.000,  45, "Solve_Succeeded"),
    (15, 5,  0.277, 0.232, -0.17,   2.3, 179.6,   0.000,   0.000,  59, "Solve_Succeeded"),
    (16, 6,  0.290, 0.234, -0.39,  24.9, 115.8,  16.813, 149.647, 132, "Solve_Succeeded"),
    (17, 6,  0.412, 0.276,  0.72,  80.5,  62.8, 190.890, 188.274, 132, "Solve_Succeeded"),
    (18, 6,  0.444, 0.312,  0.89,  20.1,  82.7,  14.002, 131.514,  71, "Solve_Succeeded"),
    (19, 7,  0.346, 0.337, -1.31,   8.0, 121.6,   0.000,  83.153,  38, "Solve_Succeeded"),
    (20, 7,  0.306, 0.353, -2.44,  18.0, 113.3,   0.000, 391.969,   0, "ALREADY_COLLAPSED"),
    (21, 7,  0.308, 0.387, -3.56,  21.1, 105.4,   0.000, 122.239,   0, "ALREADY_COLLAPSED"),
    (22, 8,  0.331, 0.395, -3.35,  42.0,  72.8,   0.000,  53.654,   0, "ALREADY_COLLAPSED"),
    (23, 8,  0.427, 0.393, -0.51,  57.3,  54.7,  31.381,  77.437, 142, "Solve_Succeeded"),
    (24, 8,  0.365, 0.384, -1.97,  26.3,  81.2,   0.000,   0.000,   0, "ALREADY_COLLAPSED"),
    (25, 9,  0.397, 0.354, -0.69,  99.3,  60.4,  76.411,  34.349, 135, "Solve_Succeeded"),
    (26, 9,  0.475, 0.347,  1.02, 143.2,  51.6, 355.534, 465.111, 129, "Solve_Succeeded"),
    (27, 9,  0.405, 0.334, -0.21,   9.3,  68.2,   0.001,   0.000,  93, "Solve_Succeeded"),
    (28, 10, 0.425, 0.323,  0.20,  51.0,  63.8,  78.687, 185.810, 122, "Solve_Succeeded"),
    (29, 10, 0.370, 0.312, -0.46,   0.0,  65.9,   0.000,   0.000,  75, "Solved_To_Acceptable_Level"),
    (30, 10, 0.312, 0.285, -0.98,   0.0,  81.2,   0.000,   0.004,  50, "Solved_To_Acceptable_Level"),
]

BEED_ROWS = [
    (10, 4,  0.220, 0.204, -0.06,   3.0, 118.0,   0.355,   0.000,  64, "Solve_Succeeded"),
    (11, 4,  0.269, 0.195,  2.87,   3.7,  86.4,   0.003,   0.000,  99, "Solve_Succeeded"),
    (12, 4,  0.229, 0.202,  1.13,   1.7, 122.8,   0.366,   0.376,  67, "Solve_Succeeded"),
    (13, 5,  0.220, 0.201,  0.31,  17.6, 122.2,   3.231,   0.000,  56, "Solve_Succeeded"),
    (14, 5,  0.226, 0.202,  0.88,   0.0, 118.2,   0.000,   0.000,  55, "Solve_Succeeded"),
    (15, 5,  0.217, 0.187, -0.15,  12.3, 161.0,   0.704,   0.000,  90, "Solve_Succeeded"),
    (16, 6,  0.229, 0.172, -0.37,  43.3, 110.2,  32.510, 157.634, 135, "Solve_Succeeded"),
    (17, 6,  0.333, 0.209,  0.36,  97.1,  61.8, 196.852, 268.290, 109, "Solve_Succeeded"),
    (18, 6,  0.389, 0.241,  0.77,  16.4,  71.0,   0.007, 144.131, 209, "Solve_Succeeded"),
    (19, 7,  0.293, 0.266, -1.06,   3.6, 102.9,   0.000,  58.564,  55, "Solved_To_Acceptable_Level"),
    (20, 7,  0.254, 0.282, -1.93,   1.6,  98.7,   0.000, 275.213,   0, "ALREADY_COLLAPSED"),
    (21, 7,  0.254, 0.330, -3.12,  22.4,  92.6,   0.000,  98.766,   0, "ALREADY_COLLAPSED"),
    (22, 8,  0.305, 0.331, -2.03,  45.3,  64.5,   0.000,  24.883,   0, "ALREADY_COLLAPSED"),
    (23, 8,  0.383, 0.329, -0.39,  61.7,  54.0,  44.548,  46.921, 115, "Solve_Succeeded"),
    (24, 8,  0.305, 0.322, -1.84,  22.2,  79.2,   0.000,   0.002,   0, "ALREADY_COLLAPSED"),
    (25, 9,  0.331, 0.296, -0.95,  91.5,  61.5,  52.630,  37.455, 120, "Solve_Succeeded"),
    (26, 9,  0.453, 0.278,  1.10, 136.5,  48.5, 430.806, 365.605, 126, "Solve_Succeeded"),
    (27, 9,  0.381, 0.271,  0.12,   7.2,  61.3,   0.000,   0.000,  31, "Solve_Succeeded"),
    (28, 10, 0.363, 0.259,  0.02,  59.6,  59.8,  83.671, 147.121, 152, "Solve_Succeeded"),
    (29, 10, 0.300, 0.248, -0.65,   0.0,  64.0,   0.000,   0.000,  56, "Solved_To_Acceptable_Level"),
    (30, 10, 0.259, 0.224, -0.88,   0.0,  74.2,   0.000,   0.000,  53, "Solved_To_Acceptable_Level"),
]


def esc(s):
    return html.escape(str(s), quote=True)


def polyline_pts(xs, ys, sx, sy):
    return " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))


def shaded_below_polys(xs, y_curve, y_ref, sx, sy, color, opacity=0.32):
    out = []
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        a0, a1 = y_curve[i] - y_ref[i], y_curve[i + 1] - y_ref[i + 1]
        if a0 <= 0 and a1 <= 0:
            pts = [(x0, y_curve[i]), (x1, y_curve[i + 1]), (x1, y_ref[i + 1]), (x0, y_ref[i])]
        elif a0 < 0 and a1 > 0:
            t = -a0 / (a1 - a0)
            xm, ym = x0 + t * (x1 - x0), y_ref[i] + t * (y_ref[i + 1] - y_ref[i])
            pts = [(x0, y_curve[i]), (xm, ym), (x0, y_ref[i])]
        elif a0 > 0 and a1 < 0:
            t = a0 / (a0 - a1)
            xm, ym = x0 + t * (x1 - x0), y_ref[i] + t * (y_ref[i + 1] - y_ref[i])
            pts = [(xm, ym), (x1, y_curve[i + 1]), (x1, y_ref[i + 1])]
        else:
            continue
        pstr = " ".join(f"{sx(px):.1f},{sy(py):.1f}" for px, py in pts)
        out.append(f'<polygon points="{pstr}" fill="{color}" fill-opacity="{opacity}" stroke="none"/>')
    return "\n".join(out)


def render_svg(out_path="latur_beed_retrospective_severity_attribution.svg"):
    W, H = 1280, 920
    pw, ph = 520, 195
    col_x = [88, 692]
    row_y = [108, 356, 604]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, Helvetica, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="38" text-anchor="middle" font-size="20" font-weight="700" fill="#1a202c">{esc("KAIROS-Ω Retrospective Collapse-Severity Attribution: 2015 vs 2013")}</text>',
        f'<text x="{W/2}" y="60" text-anchor="middle" font-size="12.5" font-weight="600" fill="#9b2c2c">{esc("SCOPE: Retrospective Severity Attribution Only — Not an Early-Warning System (V_j coincides with / lags SMA threshold)")}</text>',
    ]

    datasets = [
        ("MH_LAT_06 — Latur (Latur)", LATUR_ROWS),
        ("MH_BID_03 — Beed (Beed)", BEED_ROWS),
    ]

    def make_panel_frame(x0, y0, title, ylabel, y_min, y_max, y_ticks, show_xlabel=False):
        sx = lambda d: x0 + (d - 10.0) / 20.0 * pw
        sy = lambda v: y0 + ph - (v - y_min) / (y_max - y_min) * ph
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafbfc" stroke="#cbd5e0" stroke-width="1"/>')
        for yt in y_ticks:
            yy = sy(yt)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#4a5568">{yt:g}</text>')
        for dt in range(10, 31, 2):
            xx = sx(dt)
            parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+ph}" stroke="#edf2f7" stroke-width="1"/>')
            if show_xlabel:
                parts.append(f'<text x="{xx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-size="10.5" fill="#4a5568">{dt}</text>')
        # d16 reference marker
        x16 = sx(16)
        parts.append(f'<line x1="{x16:.1f}" y1="{y0}" x2="{x16:.1f}" y2="{y0+ph}" stroke="#718096" stroke-width="1.2" stroke-dasharray="3,3"/>')
        if title:
            parts.append(f'<text x="{x0+pw/2}" y="{y0-10}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1a202c">{esc(title)}</text>')
        if ylabel:
            cx, cy = x0 - 48, y0 + ph / 2
            parts.append(f'<text x="{cx}" y="{cy}" text-anchor="middle" font-size="11.5" fill="#2d3748" transform="rotate(-90 {cx} {cy})">{esc(ylabel)}</text>')
        if show_xlabel:
            parts.append(f'<text x="{x0+pw/2}" y="{y0+ph+34}" text-anchor="middle" font-size="11.5" fill="#2d3748">{esc("Dekad of year (d10 = Apr 1–10 ... d30 = Oct 21–31)")}</text>')
        return sx, sy

    for col, (title, rows) in enumerate(datasets):
        x0 = col_x[col]
        dek = [r[0] for r in rows]
        sm_obs = [r[2] for r in rows]
        th_col = [r[3] for r in rows]
        sma_z = [r[4] for r in rows]
        v15 = [r[7] for r in rows]
        v13 = [r[8] for r in rows]
        col_flag = [r[10] == "ALREADY_COLLAPSED" for r in rows]

        # Row 0: V_2015 vs V_2013
        sx, sy = make_panel_frame(x0, row_y[0], title, "Quasi-potential V (z-scaled)" if col == 0 else "", 0, 500, [0, 100, 200, 300, 400, 500])
        parts.append(f'<polyline fill="none" stroke="#2b6cb0" stroke-width="2" points="{polyline_pts(dek, v13, sx, sy)}"/>')
        parts.append(f'<polyline fill="none" stroke="#c53030" stroke-width="2" points="{polyline_pts(dek, v15, sx, sy)}"/>')
        for d, vv, cf in zip(dek, v13, col_flag):
            parts.append(f'<circle cx="{sx(d):.1f}" cy="{sy(vv):.1f}" r="3" fill="#2b6cb0"/>')
        for d, vv, cf in zip(dek, v15, col_flag):
            if cf:
                cx, cy = sx(d), sy(vv)
                parts.append(f'<path d="M{cx-4:.1f},{cy-4:.1f} L{cx+4:.1f},{cy+4:.1f} M{cx-4:.1f},{cy+4:.1f} L{cx+4:.1f},{cy-4:.1f}" stroke="#742a2a" stroke-width="2"/>')
            else:
                parts.append(f'<rect x="{sx(d)-2.6:.1f}" y="{sy(vv)-2.6:.1f}" width="5.2" height="5.2" fill="#c53030"/>')
        # d16 callout
        idx16 = dek.index(16)
        rel = 100.0 * (v13[idx16] - v15[idx16]) / v13[idx16]
        # Move legend into empty d10..d17 upper-left space (clear of d26 peak)
        lx, ly = x0 + 6, row_y[0] + 6
        parts.append(f'<rect x="{lx}" y="{ly}" width="202" height="48" rx="3" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e0" stroke-width="0.8"/>')
        # Place d16 callout cleanly left of the d16 line (ends at x0+150 < x16=x0+156)
        bx, by = x0 + 6, row_y[0] + 62
        parts.append(f'<line x1="{bx+144}" y1="{by+46}" x2="{sx(16)-3:.1f}" y2="{sy(v15[idx16])-3:.1f}" stroke="#744210" stroke-width="1.4"/>')
        parts.append(f'<rect x="{bx}" y="{by}" width="144" height="58" rx="4" fill="#fefcbf" stroke="#b7791f" stroke-width="1.3"/>')
        parts.append(f'<text x="{bx+7}" y="{by+17}" font-size="11.0" font-weight="700" fill="#744210">{esc(f"d16: -{rel:.1f}% vs 2013")}</text>')
        parts.append(f'<text x="{bx+7}" y="{by+34}" font-size="10.0" fill="#744210">{esc(f"V={v15[idx16]:.1f} vs {v13[idx16]:.1f}")}</text>')
        parts.append(f'<text x="{bx+7}" y="{by+51}" font-size="10.8" font-weight="700" fill="#744210">{esc("[n=1, unvalidated]")}</text>')
        parts.append(f'<line x1="{lx+8}" y1="{ly+12}" x2="{lx+26}" y2="{ly+12}" stroke="#2b6cb0" stroke-width="2"/><text x="{lx+31}" y="{ly+15}" font-size="9.5" fill="#2d3748">V_2013 (reference)</text>')
        parts.append(f'<line x1="{lx+8}" y1="{ly+26}" x2="{lx+26}" y2="{ly+26}" stroke="#c53030" stroke-width="2"/><text x="{lx+31}" y="{ly+29}" font-size="9.5" fill="#2d3748">V_2015 (drought year)</text>')
        parts.append(f'<path d="M{lx+13},{ly+36} L{lx+21},{ly+44} M{lx+13},{ly+44} L{lx+21},{ly+36}" stroke="#742a2a" stroke-width="2"/><text x="{lx+31}" y="{ly+43}" font-size="9.5" fill="#2d3748">ALREADY_COLLAPSED (V=0)</text>')

        # Row 1: SMA_z
        sx, sy = make_panel_frame(x0, row_y[1], "", "SMA_z (2015)" if col == 0 else "", -4.0, 9.5, [-4, -2, 0, 2, 4, 6, 8])
        parts.append(shaded_below_polys(dek, sma_z, [-1.5] * len(dek), sx, sy, "#f56565", 0.35))
        parts.append(f'<line x1="{x0}" y1="{sy(-1.0):.1f}" x2="{x0+pw}" y2="{sy(-1.0):.1f}" stroke="#dd6b20" stroke-width="1.3" stroke-dasharray="6,4"/>')
        parts.append(f'<line x1="{x0}" y1="{sy(-1.5):.1f}" x2="{x0+pw}" y2="{sy(-1.5):.1f}" stroke="#c53030" stroke-width="1.5" stroke-dasharray="6,3"/>')
        parts.append(f'<polyline fill="none" stroke="#2f855a" stroke-width="2" points="{polyline_pts(dek, sma_z, sx, sy)}"/>')
        for d, s in zip(dek, sma_z):
            parts.append(f'<circle cx="{sx(d):.1f}" cy="{sy(s):.1f}" r="3" fill="#2f855a"/>')
        lx, ly = x0 + pw - 178, row_y[1] + 8
        parts.append(f'<rect x="{lx}" y="{ly}" width="170" height="48" rx="3" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e0" stroke-width="0.8"/>')
        parts.append(f'<line x1="{lx+8}" y1="{ly+12}" x2="{lx+26}" y2="{ly+12}" stroke="#2f855a" stroke-width="2"/><text x="{lx+31}" y="{ly+15}" font-size="9.5" fill="#2d3748">SMA_z (2015)</text>')
        parts.append(f'<line x1="{lx+8}" y1="{ly+26}" x2="{lx+26}" y2="{ly+26}" stroke="#dd6b20" stroke-width="1.3" stroke-dasharray="5,3"/><text x="{lx+31}" y="{ly+29}" font-size="9.5" fill="#2d3748">SMA_z = -1.0</text>')
        parts.append(f'<line x1="{lx+8}" y1="{ly+40}" x2="{lx+26}" y2="{ly+40}" stroke="#c53030" stroke-width="1.5" stroke-dasharray="5,3"/><text x="{lx+31}" y="{ly+43}" font-size="9.5" fill="#2d3748">SMA_z = -1.5 (collapse)</text>')

        # Row 2: sm_obs vs th_col
        sx, sy = make_panel_frame(x0, row_y[2], "", "Root-zone moisture (m³/m³)" if col == 0 else "", 0.15, 0.50, [0.15, 0.25, 0.35, 0.45], show_xlabel=True)
        parts.append(shaded_below_polys(dek, sm_obs, th_col, sx, sy, "#f56565", 0.35))
        parts.append(f'<polyline fill="none" stroke="#c53030" stroke-width="1.8" stroke-dasharray="6,3" points="{polyline_pts(dek, th_col, sx, sy)}"/>')
        parts.append(f'<polyline fill="none" stroke="#1a365d" stroke-width="2" points="{polyline_pts(dek, sm_obs, sx, sy)}"/>')
        for d, m in zip(dek, sm_obs):
            parts.append(f'<circle cx="{sx(d):.1f}" cy="{sy(m):.1f}" r="3" fill="#1a365d"/>')
        lx, ly = x0 + 8, row_y[2] + 8
        parts.append(f'<rect x="{lx}" y="{ly}" width="166" height="48" rx="3" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e0" stroke-width="0.8"/>')
        parts.append(f'<line x1="{lx+8}" y1="{ly+12}" x2="{lx+26}" y2="{ly+12}" stroke="#1a365d" stroke-width="2"/><text x="{lx+31}" y="{ly+15}" font-size="9.5" fill="#2d3748">sm_obs (2015)</text>')
        parts.append(f'<line x1="{lx+8}" y1="{ly+26}" x2="{lx+26}" y2="{ly+26}" stroke="#c53030" stroke-width="1.8" stroke-dasharray="5,3"/><text x="{lx+31}" y="{ly+29}" font-size="9.5" fill="#2d3748">th_col (collapse threshold)</text>')
        parts.append(f'<rect x="{lx+8}" y="{ly+35}" width="18" height="10" fill="#f56565" fill-opacity="0.4"/><text x="{lx+31}" y="{ly+43}" font-size="9.5" fill="#2d3748">sm_obs ≤ th_col</text>')

    parts.append(
        f'<text x="{W/2}" y="862" text-anchor="middle" font-size="11.2" fill="#2d3748">'
        f'{esc("Flagship retrospective collapse-severity attribution example (CasADi 3.8.2 gMAM; M=25, max_iter=500, σ₁=0.03426, σ₂=0.02284; ALREADY_COLLAPSED shortcut active).")}'
        f'</text>'
    )
    parts.append(
        f'<text x="{W/2}" y="881" text-anchor="middle" font-size="11.2" fill="#2d3748">'
        f'{esc("V_j coincides with or lags the SMA collapse threshold signal (confirmed by direct IPOPT bypass test). Not an early-warning system.")}'
        f'</text>'
    )
    parts.append(
        f'<text x="{W/2}" y="900" text-anchor="middle" font-size="11.2" font-weight="600" fill="#744210">'
        f'{esc("d16 year-over-year barrier contrast (2015 is 79.4%–88.8% lower than 2013 across Beed and Latur) is n=1, unvalidated — a candidate follow-up direction, not a finished result.")}'
        f'</text>'
    )
    parts.append("</svg>\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"SAVED: {out_path} ({os.path.getsize(out_path)} bytes)")


if __name__ == "__main__":
    render_svg()

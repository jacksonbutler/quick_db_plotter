"""I–V curves: symmetric bias, dI/dV, and the waterfall with hysteresis partners.

Mirrors the Igor IV recipe (s46_d2/plotting.ipf plot_scan20, s94/IV_Scans.ipf):

    Igor                                                    Python
    VBiasFull_i = VBias_i - VBias2_i   (Vbias_many)         dp.add_vbias(scan)
    n_many(start, stop); D_many(...)                        dp.add_nD(scan, dev)
    dIdV = I / dV                                           dp.add_dIdV(scan)
    waterfall_plot(start, stop, "VBiasFull", "IBias", "n",  dp.plot_iv(scan, color_by="n",
                   hysterisis=10, offset=30E-9, skip=2)                offset=30e-9, skip=2)
    bin_image(VBiasFull_scan, n_scan, IBias_scan, ...)      dp.bin_scan(scan, "VBiasFull", "n", "IBias", ...)

Back sweeps are matched to their forward partner automatically (same gate voltages), so
`hysteresis=` is only needed if that guess is wrong; it then works like Igor's: run i + N is
the back sweep of run i.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors

from .plotting import _label_for, _scale_for

# Igor's BlueBlackRed trace colors (light blue -> navy -> black -> dark red -> salmon),
# as in the waterfall and the map markings. Also usable as cmap="blueblackred".
BLUEBLACKRED = mcolors.LinearSegmentedColormap.from_list(
    "blueblackred", ["#8080ff", "#00008b", "#000000", "#8b0000", "#ff8080"])
if "blueblackred" not in plt.colormaps():
    plt.colormaps.register(BLUEBLACKRED)


def add_vbias(scan, v1: str = "VBias", v2: str = "VBias2", name: str = "VBiasFull",
              offset: bool = False):
    """Full bias across the sample for symmetric biasing: VBiasFull = VBias - VBias2 (Vbias_many).

    If v2 isn't in the scan, VBiasFull = VBias. offset=True also adds 'Voffset' = (V1+V2)/2,
    the common-mode voltage.
    """
    scan[name] = scan[v1] - scan[v2] if v2 in scan.columns else scan[v1]
    if offset and v2 in scan.columns:
        scan["Voffset"] = (scan[v1] + scan[v2]) / 2
    return scan


def add_dIdV(scan, I: str = "IBias", V: str = "VBiasFull", name: str = "dIdV",
             smooth: int = 1):
    """Numerical dI/dV within each run (np.gradient along the sweep), in S.

    smooth > 1 first takes a centered running mean of I over `smooth` points.
    """
    def per_run(g):
        i = g[I].to_numpy(float)
        if smooth > 1:
            i = pd.Series(i).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
        v = g[V].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            return pd.Series(np.gradient(i, v), index=g.index)
    scan[name] = scan.groupby("run_id", group_keys=False)[[I, V]].apply(per_run)
    return scan


def _partners(scan, hysteresis, match_on):
    """{back_run_id: forward_run_id}: which forward sweep each back sweep belongs to."""
    first = scan.groupby("run_id").first()
    dirs = scan.groupby("run_id")["direction"].agg(lambda d: d.mode().iloc[0]) \
        if "direction" in scan.columns else pd.Series(1, index=first.index)
    fwd, back = dirs.index[dirs > 0], dirs.index[dirs < 0]
    if hysteresis:
        pool = back if len(back) else first.index
        return {r: r - hysteresis for r in pool if r - hysteresis in first.index}
    cols = [c for c in match_on if c in first.columns]
    if not cols or not len(fwd):
        return {}
    out = {}
    for r in back:
        d = np.zeros(len(fwd))
        for c in cols:
            span = np.ptp(first[c]) or 1.0
            d += np.abs(first.loc[fwd, c].to_numpy() - first.at[r, c]) / span
        tol = 1e-6 * len(cols) + 1e-3
        matches = np.where(d < tol)[0]
        if len(matches):
            # break ties (e.g. speed test at fixed gates) by nearest preceding forward run
            best = min(matches, key=lambda i: (d[i] > d[matches].min() + 1e-9,
                                               fwd[i] > r, abs(fwd[i] - r)))
            out[r] = fwd[best]
    return out


_MATCH_ON = ("Vtg", "Vbg", "Vttg", "Vgg", "Bz", "By")


def _iv_runs(scan, color_by, skip, runs, hysteresis, cmap, zscale):
    """Shared by plot_iv and mark_iv so the curve colors and the map markers always match.

    Returns (df, fwd_ids, back_of, zf, norm, cm, partner, color_by).
    """
    df = scan if runs is None else scan[scan["run_id"].isin(list(runs))]
    color_by = color_by or "run_id"
    if color_by not in df.columns:
        color_by = "run_id"
    partner = _partners(df, hysteresis, _MATCH_ON)
    all_ids = sorted(df["run_id"].unique())
    fwd_ids = [r for r in all_ids if r not in partner][::max(1, int(skip))]
    back_of = {}
    for b, f in partner.items():
        back_of.setdefault(f, []).append(b)
    zval = df.groupby("run_id")[color_by].mean()
    zs = _scale_for(color_by, zscale) if color_by != "run_id" else 1.0
    zf = np.array([zval[r] for r in fwd_ids], float) * zs
    zmin, zmax = (np.nanmin(zf), np.nanmax(zf)) if len(zf) else (0, 1)
    norm = mcolors.Normalize(zmin, zmax if zmax > zmin else zmin + 1)
    return df, fwd_ids, back_of, zf, norm, plt.get_cmap(cmap), partner, color_by


def plot_iv(scan, x: str = "VBiasFull", y: str = "IBias", *, color_by: str | None = "n",
            offset: float = 0.0, skip: int = 1, runs=None, hysteresis: int | None = None,
            back: bool = True, arrows: bool = True, cmap=BLUEBLACKRED, xscale=None, yscale=None,
            xlabel=None, ylabel=None, zlabel=None, zscale=None, subtract_avg: bool = False,
            logy=False, ax=None, figsize=(5.5, 4.5), lw=1.5, colorbar=True):
    """Waterfall of I–V curves, one line per run, colored by `color_by` (waterfall_plot).

    Forward sweeps are solid; each back sweep is dashed in its forward partner's color and
    offset (Igor's hysterisis=). Partners are found by matching the gate voltages; pass
    hysteresis=N to pair run i with run i+N instead. back=False hides the back sweeps.

    offset: total spread (in y's own units, e.g. A) — line k is shifted by
            offset * (z_k - zmin) / (zmax - zmin), as in Igor.
    skip:   plot every skip-th forward run (and its partner).
    color_by: a column that is constant per run (n, D, Vbg, Bz, ...), or None/"run_id" for file number.
    subtract_avg: subtract each curve's mean first (Igor subtractavg="True").
    logy:   plot |y| on a log axis (useful when the current spans decades).
    Axes default to mV and nA.
    """
    df, fwd_ids, back_of, zf, norm, cm, partner, color_by = _iv_runs(
        scan, color_by, skip, runs, hysteresis, cmap, zscale)
    zmin, zmax = (np.nanmin(zf), np.nanmax(zf)) if len(zf) else (0.0, 0.0)

    sx = _scale_for(x, xscale)
    sy = _scale_for(y, yscale)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    n_per_run = df.groupby("run_id")["n"].mean() * _scale_for("n", None) if "n" in df.columns else None
    D_per_run = df.groupby("run_id")["D"].mean() * _scale_for("D", None) if "D" in df.columns else None
    plotted = []

    def draw(rid, z, ls):
        g = df[df["run_id"] == rid]
        yy = g[y].to_numpy(float)
        if subtract_avg:
            yy = yy - np.nanmean(yy)
        frac = (z - zmin) / (zmax - zmin) if zmax > zmin else 0.0
        yy = yy + offset * frac
        if logy:
            yy = np.abs(yy)
        (line,) = ax.plot(g[x] * sx, yy * sy, color=cm(norm(z)), lw=lw, ls=ls, picker=5)
        line._dbplot_iv = (
            rid,
            float(n_per_run[rid]) if n_per_run is not None else None,
            float(D_per_run[rid]) if D_per_run is not None else None,
            z,
            "up" if ls == "-" else "down",
        )
        plotted.append(line)

    has_back = False
    for rid, z in zip(fwd_ids, zf):
        draw(rid, z, "-")
        if back:
            for b in back_of.get(rid, []):
                draw(b, z, (0, (4, 2)))
                has_back = True
    if arrows and len(fwd_ids):
        kw_arr = dict(xycoords="axes fraction", textcoords="axes fraction")
        ax.annotate("", xy=(0.76, 0.92), xytext=(0.56, 0.92),
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=2.0, mutation_scale=14),
                    **kw_arr)
        if has_back:
            ax.annotate("", xy=(0.24, 0.92), xytext=(0.44, 0.92),
                        arrowprops=dict(arrowstyle="-|>", color="k", lw=2.0, ls=(0, (4, 2)),
                                        mutation_scale=14),
                        **kw_arr)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(_label_for(x, xlabel))
    ax.set_ylabel(_label_for(y, ylabel))
    if colorbar and len(zf):
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
        ax.figure.colorbar(sm, ax=ax, label=zlabel or _label_for(color_by, None))
    ax._dbplot_partners = partner               # for checking the pairing

    # click any curve to inspect its density / D / run_id
    callout = [None]
    picked_line = [None]

    def on_pick(event):
        tb = getattr(ax.figure.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return
        line = event.artist
        info = getattr(line, "_dbplot_iv", None)
        if info is None or line not in plotted:
            return

        # clicking the highlighted curve again clears the highlight and label
        if picked_line[0] is line:
            line.set_linewidth(lw)
            picked_line[0] = None
            if callout[0] is not None:
                callout[0].remove()
                callout[0] = None
            ax.figure.canvas.draw_idle()
            return

        rid, n_val, D_val, z_val, sdir = info
        parts = [f"run {rid} ({sdir})"]
        if n_val is not None:
            parts.append(f"n = {n_val:.3g} ×10¹² cm⁻²")
        if D_val is not None:
            parts.append(f"D = {D_val:.3g} V/nm")
        if color_by not in ("n", "D", "run_id"):
            parts.append(f"{color_by} = {z_val:.3g}")
        txt = "\n".join(parts)

        if picked_line[0] is not None:
            picked_line[0].set_linewidth(lw)
        line.set_linewidth(lw + 1.5)
        picked_line[0] = line

        if callout[0] is not None:
            callout[0].remove()
        me = event.mouseevent
        callout[0] = ax.annotate(
            txt, xy=(me.xdata, me.ydata), xytext=(8, 8), textcoords="offset points",
            fontsize=8, color="k", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.4", alpha=0.92),
        )
        ax.figure.canvas.draw_idle()

    ax._dbplot_pick_cid = ax.figure.canvas.mpl_connect("pick_event", on_pick)
    return ax


def mark_iv(ax, scan, x: str = "n", y: str = "D", *, color_by: str | None = "n",
            skip: int = 1, runs=None, hysteresis: int | None = None, cmap=BLUEBLACKRED,
            zscale=None, xscale=None, yscale=None, s: float = 70, edgecolor="none",
            label: bool | str = False, **kw):
    """Mark where each I–V curve was taken on an existing map (one dot per gate setting).

    Dots get the same colors as plot_iv with the same color_by / cmap / skip, so each dot
    matches its curve in the waterfall. Back sweeps sit on their forward partner and aren't
    drawn twice. On an imageplot the axis units are picked up from the plot; otherwise the
    default scales for x / y are used (n in 1e12 cm^-2, D in V/nm).

    label: True writes the file number next to each dot; a format string like "{n:.2f}"
           writes the color_by value instead.
    Returns the PathCollection from ax.scatter.

        ax = dp.imageplot(I_map, ...)
        dp.mark_iv(ax, iv_scan)            # iv_scan needs n, D: dp.add_nD(iv_scan, dev)
    """
    missing = {x, y} - set(scan.columns)
    if missing:
        raise KeyError(f"{sorted(missing)} not in the IV scan: run dp.add_nD(scan, dev) first")
    df, fwd_ids, _, zf, norm, cm, _, color_by = _iv_runs(
        scan, color_by, skip, runs, hysteresis, cmap, zscale)
    sx, sy = getattr(ax, "_dbplot_scales", (None, None))
    sx = _scale_for(x, xscale) if xscale is not None or sx is None else sx
    sy = _scale_for(y, yscale) if yscale is not None or sy is None else sy
    pos = df.groupby("run_id")[[x, y]].mean()
    px = pos.loc[fwd_ids, x].to_numpy() * sx
    py = pos.loc[fwd_ids, y].to_numpy() * sy

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    sc = ax.scatter(px, py, c=[cm(norm(z)) for z in zf], s=s, edgecolors=edgecolor,
                    zorder=5, clip_on=True, **kw)
    ax.set_xlim(xlim), ax.set_ylim(ylim)             # don't let the dots rescale the map
    if label:
        for rid, xi, yi, z in zip(fwd_ids, px, py, zf):
            txt = str(rid) if label is True else label.format(**{color_by: z, "run_id": rid})
            ax.annotate(txt, (xi, yi), xytext=(5, 3), textcoords="offset points",
                        fontsize=7, color="k", zorder=6)
    return sc

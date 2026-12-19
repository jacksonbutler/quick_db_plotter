"""Plotting helpers that mirror Plotting.ipf (imagePlot / imageScale / plot / ScatterPlotImage).

    Igor                                                  Python
    imageplot(R_map, nlabel, Dlabel, RxxkohmLabel,        imageplot(R_map, nlabel, Dlabel, RxxkOhmLabel,
              color=rdblucolortab, reversecolor="True")             cmap="RdBu_r",
    imagescale(-50E3, 50E3, ...)                                     vmin=-50e3, vmax=50e3)
    imagescale(10, 5E4, lgz="True")                                  log=True, vmin=10, vmax=5e4
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors

from .binning import Map
from .constants import DEFAULT_LABELS, DEFAULT_SCALES

IGOR_COLORTABLES = Path("~/Documents/WaveMetrics/ColorTables").expanduser()


def load_igor_colortable(name_or_path, reverse: bool = False):
    """Load one of the Igor ColorTables/*.txt files (R G B columns in 0..1) as a colormap.

    e.g. load_igor_colortable("berlin") reads ~/Documents/WaveMetrics/ColorTables/berlin_colormap.txt
    """
    p = Path(name_or_path).expanduser()
    if not p.exists():
        p = IGOR_COLORTABLES / f"{name_or_path}_colormap.txt"
    rgb = np.loadtxt(p, comments=None, skiprows=_header_rows(p))[:, :3]
    if rgb.max() > 1:
        rgb = rgb / rgb.max()
    if reverse:
        rgb = rgb[::-1]
    return mcolors.ListedColormap(rgb, name=p.stem)


def _header_rows(p):
    n = 0
    with open(p) as f:
        for line in f:
            try:
                [float(t) for t in line.split()[:3]]
                return n
            except ValueError:
                n += 1
    return n


_MAX_FIG_WIDTH = [9.0]   # inches; ~900 px with the interactive backend, fits a notebook cell


def set_fig_width(inches: float):
    """Max total width (inches) of figures made by panels(); ~100 px per inch in a notebook.

    The interactive (%matplotlib widget) figures don't shrink or scroll, so anything wider
    than the output cell gets cut off. Raise this for a wide window, lower it for a narrow one.
    """
    _MAX_FIG_WIDTH[0] = float(inches)


def panels(n: int = 1, ncols: int | None = None, panel=(4.4, 3.6), max_width=None):
    """A figure with n map panels that fits the notebook width.

    Panels go side by side until the row would be wider than max_width (default from
    set_fig_width, 9 in), then wrap onto more rows. Returns (fig, list_of_axes).

        fig, axs = dp.panels(3)          # instead of plt.subplots(1, 3, figsize=(16, 4.5))
    """
    import math
    max_width = max_width or _MAX_FIG_WIDTH[0]
    pw, ph = panel
    if ncols is None:
        ncols = max(1, min(n, int(max_width // pw)))
    nrows = math.ceil(n / ncols)
    width = min(max_width, ncols * pw)
    height = nrows * ph * width / (ncols * pw)       # shrink panels evenly if capped
    fig, axs = plt.subplots(nrows, ncols, figsize=(width, height), constrained_layout=True,
                            squeeze=False)
    axs = list(axs.ravel())
    for ax in axs[n:]:
        ax.remove()
    return fig, axs[:n]


def _scale_for(name, given):
    if given is not None:
        return given
    return DEFAULT_SCALES.get(name, 1.0)


def _label_for(name, given):
    if given is not None:
        return given
    return DEFAULT_LABELS.get(name, name)


def imageplot(m: Map, xlabel=None, ylabel=None, zlabel=None, *, cmap="RdBu_r",
              vmin=None, vmax=None, log=False, xscale=None, yscale=None, zscale=1.0,
              ax=None, title=None, figsize=(5.5, 4.5), colorbar=True, **kw):
    """Show a Map as an image with a colorbar.

    xscale/yscale multiply the axes before plotting; by default n (m^-2) is shown in
    1e12 cm^-2 and D (V/m) in V/nm when the map's x/y names are 'n'/'D'.
    zscale multiplies z (e.g. 1e-3 for kOhm). vmin/vmax are in the scaled z units.
    """
    sx = _scale_for(m.xname, xscale)
    sy = _scale_for(m.yname, yscale)
    x, y, z = m.x * sx, m.y * sy, m.z * zscale

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    if isinstance(cmap, str) and cmap.endswith("_igor"):
        cmap = load_igor_colortable(cmap[:-5])
    norm = None
    if log:
        zpos = z[np.isfinite(z) & (z > 0)]
        norm = mcolors.LogNorm(vmin=vmin or (zpos.min() if zpos.size else 1),
                               vmax=vmax or (zpos.max() if zpos.size else 10))
        vmin = vmax = None

    def edges(c):
        if len(c) == 1:
            return np.array([c[0] - 0.5, c[0] + 0.5])
        d = np.diff(c)
        return np.concatenate([[c[0] - d[0] / 2], c[:-1] + d / 2, [c[-1] + d[-1] / 2]])

    im = ax.pcolormesh(edges(x), edges(y), z.T, cmap=cmap, vmin=vmin, vmax=vmax,
                       norm=norm, shading="flat", **kw)
    ax._dbplot_scales = (sx, sy)                 # so overlays (mark_iv) use the same units
    ax.set_xlim(min(x[0], x[-1]), max(x[0], x[-1]))
    ax.set_ylim(min(y[0], y[-1]), max(y[0], y[-1]))
    ax.set_xlabel(_label_for(m.xname, xlabel))
    ax.set_ylabel(_label_for(m.yname, ylabel))
    if title is not None or m.name:
        ax.set_title(title if title is not None else m.name, fontsize=10)
    if colorbar:
        cb = ax.figure.colorbar(im, ax=ax)
        cb.set_label(zlabel if zlabel is not None else m.zname)
    _add_cursor_readout(ax, im, x, y, z,
                        _plain(_label_for(m.xname, xlabel)), _plain(_label_for(m.yname, ylabel)),
                        _plain(zlabel if zlabel is not None else m.zname))
    return ax


def _plain(label) -> str:
    """Matplotlib mathtext label -> plain text for the status bar, e.g. '$R_{xx}$ (k$\\Omega$)' -> 'R_xx (kΩ)'."""
    s = str(label or "")
    sup = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
    s = re.sub(r"\^\{?(-?\d+)\}?", lambda mt: mt.group(1).translate(sup), s)   # 10^{12} -> 10¹²
    s = re.sub(r"_\{([^}]*)\}", r"_\1", s)                                     # R_{xx} -> R_xx
    for a, b in [(r"\Omega", "Ω"), (r"\partial", "∂"), (r"\mu", "μ"), (r"\nu", "ν"),
                 (r"\mathrm", ""), ("$", ""), ("{", ""), ("}", ""), ("^", ""), ("\\", "")]:
        s = s.replace(a, b)
    return s


def _split_unit(label):
    """'n (1e12 cm-2)' -> ('n', '1e12 cm-2'); 'R' -> ('R', '')."""
    if label.endswith(")") and " (" in label:
        name, unit = label.rsplit(" (", 1)
        return name, unit[:-1]
    return label, ""


def _add_cursor_readout(ax, im, x, y, z, xlabel, ylabel, zlabel):
    """Hovering shows 'x = ..  y = ..  z = ..' (plotted units) for the bin under the cursor.

    Needs an interactive backend: `%matplotlib widget` in a notebook, or a normal plot window.
    """
    (xn, xu), (yn, yu), (zn, zu) = _split_unit(xlabel), _split_unit(ylabel), _split_unit(zlabel)

    def nearest(c, v):
        return int(np.argmin(np.abs(c - v)))

    def fmt(xd, yd):
        i, j = nearest(x, xd), nearest(y, yd)
        val = z[i, j]
        val_s = "empty bin" if not np.isfinite(val) else f"{val:.5g} {zu}".strip()
        return f"{xn} = {xd:.4g} {xu}   {yn} = {yd:.4g} {yu}   {zn} = {val_s}"

    def lookup(xd, yd):
        """Bin center (plotted units), its value, and the readout line for a point (or None)."""
        if not (min(x[0], x[-1]) <= xd <= max(x[0], x[-1]) and
                min(y[0], y[-1]) <= yd <= max(y[0], y[-1])):
            return None
        i, j = nearest(x, xd), nearest(y, yd)
        return x[i], y[j], z[i, j], fmt(x[i], y[j])

    ax.format_coord = fmt
    im.get_cursor_data = lambda event: None      # don't append matplotlib's own [value]
    ax._dbplot_readout = fmt                     # handy for testing: ax._dbplot_readout(x, y)
    ax._dbplot_lookup = lookup                   # used by click_readout()
    ax._dbplot_units = (xn, xu, yn, yu, zn, zu)


def click_readout(fig=None, *, linked=True, color="k"):
    """Click a map to read off (x, y) and the plotted value; right-click clears.

    Works on every imageplot in `fig` (default: the current figure). A click marks the bin
    under the cursor with a '+' and writes 'n = ..  D = ..  R = ..' in the panel's corner.
    linked=True also marks the same (x, y) on every other map in the figure, with that map's
    own value (e.g. click an Rxx map, read Rxy at the same point). Clicks made while the
    toolbar's zoom/pan tool is on are ignored.

    Needs an interactive backend (`%matplotlib widget` in a notebook). Returns a list that
    collects every clicked point as {'x': .., 'y': .., '<panel title>': value, ...}.

        fig = plot_symmetrized("V_xy"); picks = dp.click_readout(fig)
    """
    fig = fig or plt.gcf()
    maps = [a for a in fig.axes if hasattr(a, "_dbplot_lookup")]
    picks, artists = [], []

    def clear():
        for a in artists:
            a.remove()
        artists.clear()

    def mark(ax, xd, yd):
        hit = ax._dbplot_lookup(xd, yd)
        if hit is None:
            return None
        xc, yc, val, _ = hit
        xn, xu, yn, yu, zn, zu = ax._dbplot_units
        val_s = "empty bin" if not np.isfinite(val) else f"{val:.4g} {zu}".strip()
        artists.append(ax.plot(xc, yc, "+", color=color, ms=12, mew=1.5)[0])
        artists.append(ax.text(0.02, 0.98, f"{xn} = {xc:.4g} {xu}\n{yn} = {yc:.4g} {yu}\n{zn} = {val_s}",
                               transform=ax.transAxes, va="top", ha="left", fontsize=8,
                               bbox=dict(boxstyle="round", fc="white", ec="0.5", alpha=0.85)))
        return xc, yc, val

    def on_click(event):
        tb = getattr(fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return                                  # zooming / panning
        if event.button == 3:                       # right-click: clear
            clear(); fig.canvas.draw_idle(); return
        if event.button != 1 or event.inaxes not in maps or event.xdata is None:
            return
        clear()
        targets = maps if linked else [event.inaxes]
        point = {}
        for ax in targets:
            got = mark(ax, event.xdata, event.ydata)
            if got is None:
                continue
            if ax is event.inaxes:
                point["x"], point["y"] = float(got[0]), float(got[1])
            point[_plain(ax.get_title()) or f"axes{maps.index(ax)}"] = float(got[2])
        picks.append(point)
        fig.canvas.draw_idle()

    fig._dbplot_click_cid = fig.canvas.mpl_connect("button_press_event", on_click)
    return picks


def imagescale(ax, vmin, vmax, log=None):
    """Change the color range of an existing imageplot (imageScale)."""
    im = ax.collections[0]
    if log is True:
        im.set_norm(mcolors.LogNorm(vmin=vmin, vmax=vmax))
    elif log is False:
        im.set_norm(mcolors.Normalize(vmin=vmin, vmax=vmax))
    else:
        im.set_clim(vmin, vmax)
    return ax


def plot(x, y, xlabel=None, ylabel=None, *, logx=False, logy=False, r=None, rlabel=None,
         yerr=None, xerr=None, xscale=1.0, yscale=1.0, ax=None, label=None,
         figsize=(5.5, 4.5), **kw):
    """1D plot (plot()), with an optional second y-axis on the right (namer/raxis)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    x = np.asarray(x) * xscale
    y = np.asarray(y) * yscale
    kw.setdefault("color", "k")
    kw.setdefault("lw", 1.5)
    if yerr is not None or xerr is not None:
        ax.errorbar(x, y, yerr=yerr, xerr=xerr, label=label, **kw)
    else:
        ax.plot(x, y, label=label, **kw)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if r is not None:
        ax2 = ax.twinx()
        ax2.plot(x, np.asarray(r), color="#990000", lw=kw["lw"])
        ax2.tick_params(axis="y", colors="#990000")
        if rlabel:
            ax2.set_ylabel(rlabel, color="#990000")
        return ax, ax2
    return ax


def plot_runs(scan, x: str, y: str, *, runs=None, color_by="run_id", cmap="viridis",
              xscale=None, yscale=1.0, ax=None, where=None, xlabel=None, ylabel=None,
              colorbar=True, offset=0.0, figsize=(5.5, 4.5), **kw):
    """Overlay every run as its own line, colored along a colormap (colormapTraceColor).

    offset > 0 adds a vertical offset per run (WaterFall_plotting).
    """
    df = scan if where is None else (scan.query(where) if isinstance(where, str) else scan[where])
    if runs is not None:
        df = df[df["run_id"].isin(list(runs))]
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    sx = _scale_for(x, xscale)
    groups = list(df.groupby("run_id"))
    cvals = np.array([g[color_by].iloc[0] for _, g in groups], float)
    norm = mcolors.Normalize(np.nanmin(cvals), np.nanmax(cvals)) if len(cvals) else None
    cm = plt.get_cmap(cmap)
    for k, ((rid, g), cv) in enumerate(zip(groups, cvals)):
        ax.plot(g[x] * sx, g[y] * yscale + k * offset, color=cm(norm(cv)), lw=1, **kw)
    ax.set_xlabel(_label_for(x, xlabel))
    ax.set_ylabel(ylabel or y)
    if colorbar and norm is not None:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
        ax.figure.colorbar(sm, ax=ax, label=color_by)
    return ax


def plot_bilayer(scan, xpnts=None, ypnts=None, xstart=None, xstop=None, ystart=None,
                 ystop=None, *, where=None, cmap="RdBu_r", x="n", y="D",
                 ncols=None, plot_kw=None):
    """Vttg, nbilayer and Dbilayer binned on the (n, D) grid, side by side.

    Same as the s24 plot_scanN block:
        bin_image(n_scan, D_scan, nbilayer_scan, nbilayer_scan_map, ...)
        imagePlot(nbilayer_scan_map, nlabel, Dlabel, nbilayerlabel, color=rdblucolortab, ...)
    Run dp.add_bilayer(scan, dev) first. plot_kw: {column: dict(vmin=..., vmax=..., ...)}.
    Returns (fig, axs, maps) with maps = {"Vttg": Map, "nbilayer": Map, "Dbilayer": Map}.
    """
    from .binning import bin_scan, suggest_pnts
    missing = {"Vttg", "nbilayer", "Dbilayer"} - set(scan.columns)
    if missing:
        raise KeyError(f"{sorted(missing)} not in scan: run dp.add_bilayer(scan, dev) first")
    sx, sy = suggest_pnts(scan, where)
    xpnts, ypnts = xpnts or sx, ypnts or sy
    plot_kw = plot_kw or {}

    fig, axs = panels(3, ncols=ncols)
    maps = {}
    for ax, z in zip(axs, ["Vttg", "nbilayer", "Dbilayer"]):
        m = bin_scan(scan, x, y, z, xpnts, ypnts, xstart, xstop, ystart, ystop, where=where)
        m.name = f"{z}_map"
        kw = dict(cmap=cmap, zscale=DEFAULT_SCALES.get(z, 1.0), zlabel=DEFAULT_LABELS.get(z, z))
        if np.nanmax(m.z) == np.nanmin(m.z):       # constant (e.g. TTG held fixed)
            v = np.nanmax(m.z) * kw["zscale"]
            kw.update(vmin=v - 1, vmax=v + 1)
            m.name += f"  (constant {v:g})"
        kw.update(plot_kw.get(z, {}))
        imageplot(m, ax=ax, **kw)
        maps[z] = m
    return fig, axs, maps


def scatter_image(scan, x: str, y: str, z: str, *, cmap="RdBu_r", vmin=None, vmax=None,
                  log=False, xscale=None, yscale=None, zscale=1.0, s=2, ax=None,
                  xlabel=None, ylabel=None, zlabel=None, where=None, figsize=(5.5, 4.5)):
    """Raw points colored by z, no binning (ScatterPlotImage). Good for a first look."""
    df = scan if where is None else (scan.query(where) if isinstance(where, str) else scan[where])
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    norm = mcolors.LogNorm(vmin, vmax) if log else None
    sc = ax.scatter(df[x] * _scale_for(x, xscale), df[y] * _scale_for(y, yscale),
                    c=df[z] * zscale, s=s, cmap=cmap, norm=norm,
                    vmin=None if log else vmin, vmax=None if log else vmax, lw=0)
    ax.set_xlabel(_label_for(x, xlabel))
    ax.set_ylabel(_label_for(y, ylabel))
    ax.figure.colorbar(sc, ax=ax, label=zlabel or z)
    return ax

"""Plotting helpers that mirror Plotting.ipf (imagePlot / imageScale / plot / ScatterPlotImage).

    Igor                                                  Python
    imageplot(R_map, nlabel, Dlabel, RxxkohmLabel,        imageplot(R_map, nlabel, Dlabel, RxxkOhmLabel,
              color=rdblucolortab, reversecolor="True")             cmap="RdBu_r",
    imagescale(-50E3, 50E3, ...)                                     vmin=-50e3, vmax=50e3)
    imagescale(10, 5E4, lgz="True")                                  log=True, vmin=10, vmax=5e4
"""
from __future__ import annotations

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
    ax.set_xlim(min(x[0], x[-1]), max(x[0], x[-1]))
    ax.set_ylim(min(y[0], y[-1]), max(y[0], y[-1]))
    ax.set_xlabel(_label_for(m.xname, xlabel))
    ax.set_ylabel(_label_for(m.yname, ylabel))
    if title is not None or m.name:
        ax.set_title(title if title is not None else m.name, fontsize=10)
    if colorbar:
        cb = ax.figure.colorbar(im, ax=ax)
        cb.set_label(zlabel if zlabel is not None else m.zname)
    return ax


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

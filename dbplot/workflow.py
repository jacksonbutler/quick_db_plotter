"""plot_scan(): the whole Igor plot_scanN() recipe in one call.

Igor (s24/plotting.ipf)                        here
-------------------------------------------    ------------------------------------------
loadandGraphAll / conc(start, stop, ...)       scan = conc(db, start, stop, names=dev.names)
n_scan = cbg*Vbg + Ctg*Vtg - noff              add_nD(scan, dev)
D_scan = ec*(Ctg*Vtg - cbg*Vbg)/(2 e0) - doff
R_scan = V_x*0.001/I_x                         add_R(scan, "V_x", "I_x", dev)
bin_image(n, D, R, R_map, xpnts, ypnts, ...)   maps["R"] = bin_scan(scan, "n", "D", "R", ...)
if plot == "True": imageplot(...)              plot=True
"""
from __future__ import annotations

from types import SimpleNamespace

from .binning import bin_scan, suggest_pnts
from .load import conc
from .plotting import imageplot
from .transforms import Device, add_nD, add_R


def plot_scan(db, dev: Device | str, start=None, stop=None, *, runs=None,
              maps=("R",), x="n", y="D", xpnts=None, ypnts=None,
              xstart=None, xstop=None, ystart=None, ystop=None,
              direction=None, plot=True, plot_kw=None, type=0, extra=None,
              round_gates=None):
    """Load runs start..stop, compute n, D, R, bin each column in `maps` vs (x, y), and plot.

    direction: None (both), 1 / -1 (only points where the swept gate goes up / down), or
               "split" for separate "<z>_up" and "<z>_down" maps.
    xpnts/ypnts default to points per sweep (for that direction) and number of runs.
    plot_kw: {column: dict(cmap=..., vmin=..., vmax=..., log=..., zscale=..., zlabel=...)}
    extra: optional function(scan, dev) to add more derived columns before binning.
    round_gates: None = use the device setting, True/False = gate_res() on/off.

    Returns a namespace with .scan (DataFrame), .maps (dict of Map) and .dev.
    """
    if isinstance(dev, str):
        dev = Device.from_yaml(dev)
    scan = conc(db, start, stop, names=dev.names, runs=runs, type=type)
    if {"Vtg", "Vbg"} <= set(scan.columns):
        add_nD(scan, dev, round_gates=round_gates)
    if {"V_x", "I_x"} <= set(scan.columns):
        add_R(scan, "V_x", "I_x", dev)
    if extra is not None:
        extra(scan, dev)

    plot_kw = plot_kw or {}

    out = {}
    dirs = {"up": 1, "down": -1} if direction == "split" else {"": direction}
    for z in maps:
        for tag, d in dirs.items():
            where = None if d is None else f"direction == {d}"
            sx, sy = suggest_pnts(scan, where)
            m = bin_scan(scan, x, y, z, xpnts or sx, ypnts or sy,
                         xstart, xstop, ystart, ystop, where=where)
            key = f"{z}_{tag}" if tag else z
            m.name = key + "_map"
            out[key] = m
            if plot:
                imageplot(m, **plot_kw.get(z, {}))
    return SimpleNamespace(scan=scan, maps=out, dev=dev)
